use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::FuturesUnordered;
use tokio::sync::mpsc;

use super::{
    ChunkRecognition, ChunkRecognizer, Recognition, RecognitionGap, RecognitionPart, Transcriber,
    Transcription,
};
use crate::audio::{
    AudioChunk, Decoder, DecoderGuard, Padding, SAMPLE_RATE, duration_to_samples, sample_to_f32,
    samples_to_duration, samples_to_seconds, seconds_to_samples,
};
use crate::error::task_result;
use crate::event::{Progress, TranscribeEvent};
use crate::segment::{Merger, Segmenter, SpeechGroup, SpeechSpan};
use crate::types::timestamp_millis;
use crate::{Error, ErrorChain, Result, Segment, Word};

/// What to do when a chunk still fails after the recognizer's own retries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OnChunkError {
    /// Fail the whole file, so a rerun can produce a complete transcript.
    #[default]
    Abort,
    /// Leave the chunk out of the transcript and continue.
    Skip,
}

/// Options for [`ChunkedTranscriber`].
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkOptions {
    /// Longest chunk sent to the recognizer, before padding. Spans longer than this are split
    /// (configure the segmenter with the same limit to split at pauses).
    pub max_chunk: Duration,
    /// Merge consecutive speech spans up to `max_chunk`: fewer requests and more context per
    /// request, but longer segments.
    pub merge: bool,
    /// Audio added on both sides of each chunk; 0.5 s of silence by default, because
    /// recognizers such as Wit drop words that start or end right at the chunk edge.
    pub padding: Option<Padding>,
    /// What to do with chunks that fail after the recognizer's retries.
    pub on_error: OnChunkError,
    /// Requests in flight at once. Defaults to the recognizer's
    /// [`ChunkRecognizer::max_in_flight`].
    pub max_in_flight: Option<usize>,
    /// Resend speech the recognizer skipped: when a chunk's words leave at least this much
    /// detected speech uncovered, that stretch goes out again as its own request, for
    /// recognizers such as Wit that sometimes stop transcribing partway through a chunk. Needs
    /// word timings, so it is rejected when [`ChunkRecognizer::word_timings`] is false. `None`,
    /// the default, sends each chunk once.
    pub resend_gaps: Option<Duration>,
}

impl Default for ChunkOptions {
    fn default() -> Self {
        Self {
            max_chunk: Duration::from_secs(15),
            merge: false,
            padding: Some(Padding::silence(Duration::from_millis(500))),
            on_error: OnChunkError::Abort,
            max_in_flight: None,
            resend_gaps: None,
        }
    }
}

impl ChunkOptions {
    /// The longest audio sent per request: a chunk plus padding on both sides, counted in the
    /// whole samples that chunking and padding round them to.
    #[must_use]
    pub fn longest_request(&self) -> Duration {
        let pad = self.padding.map_or(0, Padding::samples_per_side);
        samples_to_duration(
            duration_to_samples(self.max_chunk).saturating_add(pad.saturating_mul(2)),
        )
    }
}

/// Decodes a file, segments it into speech chunks and recognizes them with a
/// [`ChunkRecognizer`], all streamed: requests start while the file is still being decoded,
/// and only the audio of unfinished chunks is kept in memory.
pub struct ChunkedTranscriber {
    decoder: Decoder,
    segmenter: Arc<dyn Segmenter>,
    recognizer: Arc<dyn ChunkRecognizer>,
    options: ChunkOptions,
}

impl std::fmt::Debug for ChunkedTranscriber {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChunkedTranscriber")
            .field("decoder", &self.decoder)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl ChunkedTranscriber {
    /// Pairs a segmenter with a recognizer. Both may also be shared `Arc`s, including
    /// `Arc<dyn Segmenter>` and `Arc<dyn ChunkRecognizer>` chosen at runtime.
    ///
    /// Fails when `options` are out of range, when [`ChunkOptions::longest_request`] exceeds
    /// the recognizer's [`ChunkRecognizer::max_audio_duration`], or when gap resends are
    /// enabled for a recognizer without word timings.
    pub fn new(
        segmenter: impl Segmenter + 'static,
        recognizer: impl ChunkRecognizer + 'static,
        options: ChunkOptions,
    ) -> Result<Self> {
        let segmenter: Arc<dyn Segmenter> = Arc::new(segmenter);
        let recognizer: Arc<dyn ChunkRecognizer> = Arc::new(recognizer);
        if duration_to_samples(options.max_chunk) == 0 {
            return Err(Error::Config(
                "maximum chunk duration must be at least one sample".into(),
            ));
        }
        if options.resend_gaps.is_some() && !recognizer.word_timings() {
            return Err(Error::Config(
                "gap resends require a recognizer with word timings; set resend_gaps to None"
                    .into(),
            ));
        }
        if let Some(gap) = options.resend_gaps
            && duration_to_samples(gap) == 0
        {
            return Err(Error::Config(
                "the gap that triggers a resend must be at least one sample".into(),
            ));
        }
        let request = options.longest_request();
        if let Some(limit) = recognizer.max_audio_duration()
            && request > limit
        {
            return Err(Error::Config(format!(
                "chunks of {:?} plus padding, {request:?} in whole samples, exceed the recognizer's {limit:?} limit",
                options.max_chunk,
            )));
        }
        Ok(Self {
            decoder: Decoder::default(),
            segmenter,
            recognizer,
            options,
        })
    }

    /// Uses a custom decoder, e.g. with explicit ffmpeg paths.
    #[must_use]
    pub fn with_decoder(mut self, decoder: Decoder) -> Self {
        self.decoder = decoder;
        self
    }

    /// Requests for the speech that `recognized` (the chunk's segments) left out.
    fn resends(&self, request: &Request, recognized: &[Segment], min_gap: usize) -> Vec<Request> {
        let regions = request.missed_speech(recognized, min_gap);
        regions
            .into_iter()
            .map(|region| {
                tracing::debug!(
                    "chunk #{}: no words for {:.2}s–{:.2}s; resending",
                    request.chunk.index,
                    samples_to_seconds(region.start),
                    samples_to_seconds(region.end)
                );
                request.resend(region, self.options.padding)
            })
            .collect()
    }

    /// Applies [`ChunkOptions::on_error`] to a request that failed after all retries; `Err`
    /// stops the file.
    fn failed(
        &self,
        meta: ChunkMeta,
        resent: bool,
        source: crate::BoxError,
        media: &Path,
        progress: &dyn Progress<TranscribeEvent>,
    ) -> Result<()> {
        match self.options.on_error {
            OnChunkError::Abort => Err(Error::Recognition {
                index: meta.index,
                start: meta.start,
                end: meta.end,
                source,
            }),
            OnChunkError::Skip => {
                tracing::warn!(
                    "skipping {}chunk #{} ({:.2}s–{:.2}s) of {}: {}",
                    if resent { "the resend of " } else { "" },
                    meta.index,
                    meta.start,
                    meta.end,
                    media.display(),
                    ErrorChain(&*source)
                );
                if !resent {
                    progress.report(TranscribeEvent::ChunkSkipped {
                        index: meta.index,
                        start: meta.start,
                        end: meta.end,
                        error: source.into(),
                    });
                }
                Ok(())
            }
        }
    }
}

#[derive(Default)]
struct Recovery {
    speech: Vec<SpeechSpan>,
    gaps: Vec<RecognitionGap>,
}

impl Recovery {
    fn finish(mut self, segments: Vec<Segment>) -> Transcription {
        self.gaps.sort_by(|a, b| a.start.total_cmp(&b.start));
        let speech_duration = samples_to_duration(self.speech.iter().map(SpeechSpan::len).sum());
        let mut unresolved = 0;
        let mut covered = 0;
        for gap in &self.gaps {
            let start = seconds_to_samples(gap.start).max(covered);
            let end = seconds_to_samples(gap.end);
            let first = self.speech.partition_point(|span| span.end <= start);
            for span in self.speech[first..]
                .iter()
                .take_while(|span| span.start < end)
            {
                unresolved += span.end.min(end).saturating_sub(span.start.max(start));
            }
            covered = covered.max(end);
        }
        Transcription {
            segments,
            gaps: self.gaps,
            speech_duration,
            unresolved_duration: samples_to_duration(unresolved),
        }
    }
}

struct FileResults<'a> {
    engine: &'a ChunkedTranscriber,
    media: &'a Path,
    progress: &'a dyn Progress<TranscribeEvent>,
    tally: Tally,
    retries: std::collections::VecDeque<Request>,
    segments: Vec<(usize, Segment)>,
    recovery: Option<&'a mut Recovery>,
}
impl FileResults<'_> {
    async fn process(&mut self, mut rx: mpsc::Receiver<Produced>, limit: usize) -> Result<()> {
        let recognizer = self.engine.recognizer.as_ref();
        let fixed = recognizer.fixed_batch_size().unwrap_or(1).clamp(1, limit);
        let mut group = Vec::new();
        let mut inflight = FuturesUnordered::new();
        // On failure or cancellation this guard stops the decoder before the
        // producer is joined, even if it is blocked reading the next sample.
        let mut _decoder_guard = None;
        let mut receiving = true;
        loop {
            while inflight.len() < limit {
                let Some(again) = self.retries.pop_front() else {
                    break;
                };
                inflight.push(recognize(recognizer, again, self.recovery.is_some()));
            }
            // Keep comparison groups file-local and separate from individual retries.
            let ready = inflight.len() < limit && (fixed == 1 || inflight.is_empty());
            tokio::select! {
                biased;
                Some((request, result)) = inflight.next(), if !inflight.is_empty() => {
                    self.record(&request, result)?;
                }
                message = rx.recv(), if receiving && ready => match message {
                    Some(Produced::Decoder(guard)) => _decoder_guard = Some(guard),
                    Some(Produced::Chunk(request)) => {
                        let meta = ChunkMeta::of(&request.chunk);
                        self.progress.report(TranscribeEvent::ChunkQueued {
                            index: meta.index,
                            start: meta.start,
                            end: meta.end,
                        });
                        if let Some(recovery) = &mut self.recovery {
                            recovery.speech.extend_from_slice(&request.speech);
                        }
                        self.tally.queued(&request);
                        if fixed == 1 {
                            inflight.push(recognize(recognizer, *request, self.recovery.is_some()));
                        } else {
                            group.push(*request);
                            if group.len() == fixed {
                                self.process_group(&mut group).await?;
                            }
                        }
                    }
                    Some(Produced::Decoded(seconds)) => {
                        self.progress.report(TranscribeEvent::Decoded { seconds });
                    }
                    Some(Produced::Segmented(chunks)) => {
                        self.progress.report(TranscribeEvent::Segmented { chunks });
                    }
                    None => {
                        receiving = false;
                        if !group.is_empty() {
                            self.process_group(&mut group).await?;
                        }
                    }
                },
                else => return Ok(()),
            }
        }
    }

    async fn process_group(&mut self, group: &mut Vec<Request>) -> Result<()> {
        let chunks: Vec<_> = group.iter().map(|r| &r.chunk).collect();
        let results = self.engine.recognizer.recognize_batch(&chunks).await;
        if results.len() == group.len() {
            for (request, result) in group.drain(..).zip(results) {
                self.record(&request, result.map(ChunkRecognition::Complete))?;
            }
        } else {
            for request in group.drain(..) {
                self.record(
                    &request,
                    Err("batch response count did not match requests".into()),
                )?;
            }
        }
        Ok(())
    }

    fn record(
        &mut self,
        request: &Request,
        result: Result<ChunkRecognition, crate::BoxError>,
    ) -> Result<()> {
        let meta = ChunkMeta::of(&request.chunk);
        let resend = matches!(request.kind, RequestKind::Resend);
        let (segments, gaps) = match result {
            Ok(ChunkRecognition::Complete(answer)) => {
                let recognized = meta.recognized(answer);
                if !resend
                    && recognized.timed
                    && let Some(min_gap) = self.engine.options.resend_gaps.map(duration_to_samples)
                {
                    for again in self.engine.resends(request, &recognized.segments, min_gap) {
                        self.tally.queued(&again);
                        self.retries.push_back(again);
                    }
                }
                (recognized.segments, Vec::new())
            }
            Ok(ChunkRecognition::Recovered(parts)) => {
                request.recovered(parts, self.engine.options.resend_gaps)?
            }
            Err(source) => {
                return self
                    .engine
                    .failed(meta, resend, source, self.media, self.progress);
            }
        };
        let missing = !gaps.is_empty();
        if let Some(recovery) = &mut self.recovery {
            for gap in gaps {
                recovery.gaps.push(gap);
                self.progress.report(TranscribeEvent::Unresolved(gap));
            }
        }
        self.tally.recognized(resend, segments.is_empty());
        if resend {
            tracing::debug!(
                "chunk #{} resend {:.2}s–{:.2}s: {} segment(s)",
                meta.index,
                meta.start,
                meta.end,
                segments.len()
            );
            if missing || !segments.is_empty() {
                split_at_gap(&mut self.segments, &meta);
            }
        } else {
            self.progress.report(TranscribeEvent::ChunkRecognized {
                index: meta.index,
                start: meta.start,
                end: meta.end,
                empty: segments.is_empty(),
            });
        }
        self.segments
            .extend(segments.into_iter().map(|s| (meta.index, s)));
        Ok(())
    }
}

#[async_trait]
impl Transcriber for ChunkedTranscriber {
    async fn transcribe(
        &self,
        media: &Path,
        progress: &dyn Progress<TranscribeEvent>,
    ) -> Result<Vec<Segment>> {
        self.run(media, progress, None).await
    }
}

impl ChunkedTranscriber {
    /// Opt in to recognizer-specific recovery and receive unresolved intervals
    /// alongside the confirmed segments. An unfinished resend can leave gaps.
    /// A cleanly completed resend is authoritative, even if it returns silence.
    /// Batch-only recognizers retain their normal batch behavior. Unhandled
    /// errors are fatal, so this cannot be combined with indiscriminate skipping.
    pub async fn transcribe_with_gaps(
        &self,
        media: &Path,
        progress: &dyn Progress<TranscribeEvent>,
    ) -> Result<Transcription> {
        if self.options.on_error == OnChunkError::Skip {
            return Err(Error::Config(
                "gap recovery requires abort on unhandled errors".into(),
            ));
        }
        let mut recovery = Recovery::default();
        let segments = self.run(media, progress, Some(&mut recovery)).await?;
        Ok(recovery.finish(segments))
    }

    async fn run(
        &self,
        media: &Path,
        progress: &dyn Progress<TranscribeEvent>,
        recovery: Option<&mut Recovery>,
    ) -> Result<Vec<Segment>> {
        let duration = self.decoder.probe_duration(media).await;
        progress.report(TranscribeEvent::Started { duration });

        let max_in_flight = self
            .options
            .max_in_flight
            .unwrap_or_else(|| self.recognizer.max_in_flight())
            .max(1);
        // Queued chunks hold audio; a short queue is enough to keep requests flowing.
        let (tx, rx) = mpsc::channel(max_in_flight.min(64) + 8);
        let producer = Producer {
            decoder: self.decoder.clone(),
            path: media.to_owned(),
            segmenter: self.segmenter.clone(),
            chunker: Chunker::new(
                duration_to_samples(self.options.max_chunk),
                self.options.merge,
                self.options.padding,
            ),
            tx,
        };
        let producer_task = tokio::task::spawn_blocking(move || producer.run());

        let mut results = FileResults {
            engine: self,
            progress,
            media,
            tally: Tally::default(),
            retries: std::collections::VecDeque::new(),
            segments: Vec::new(),
            recovery,
        };
        // Drop the receiver and outstanding requests before joining a blocked producer.
        let outcome = results.process(rx, max_in_flight).await;
        let FileResults {
            tally,
            mut segments,
            ..
        } = results;
        tracing::debug!("{}: {tally}", media.display());

        let decoding = task_result(producer_task.await);
        outcome?;
        decoding?;

        // By chunk, then by time: resent stretches land between the chunk's other utterances.
        // Stable, so segments starting together keep their order.
        segments.sort_by(|(a, x), (b, y)| a.cmp(b).then(x.start.total_cmp(&y.start)));
        Ok(segments.into_iter().map(|(_, segment)| segment).collect())
    }
}

// A successful retry may belong between words of a single original utterance.
// Its parent has already completed, and the final sort orders the three pieces.
fn split_at_gap(segments: &mut Vec<(usize, Segment)>, gap: &ChunkMeta) {
    let Some((_, host)) = segments
        .iter_mut()
        .rev()
        .find(|(index, s)| *index == gap.index && s.start < gap.start && gap.end < s.end)
    else {
        return;
    };
    let cut = host.words.partition_point(|w| w.start < gap.start);
    if cut == 0 || cut >= host.words.len() {
        return;
    }
    let words = host.words.split_off(cut);
    // A timed word may also carry standalone marks with no timestamp of their own.
    let left_tokens = host
        .words
        .iter()
        .map(|w| w.text.split_whitespace().count().max(1))
        .sum();
    let split = host
        .text
        .match_indices(|ch: char| !ch.is_whitespace())
        .filter(|(i, _)| *i == 0 || host.text[..*i].ends_with(char::is_whitespace))
        .nth(left_tokens)
        .map(|(i, _)| i)
        .or_else(|| host.text.rfind(&words[0].text));
    let text = if let Some(i) = split {
        let right = host.text.split_off(i);
        host.text.truncate(host.text.trim_end().len());
        right
    } else {
        let join = |words: &[Word]| {
            words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        };
        host.text = join(&host.words);
        join(&words)
    };
    let right = Segment {
        start: words[0].start,
        end: host.end,
        text,
        words,
    };
    host.end = host.words[cut - 1].end;
    segments.push((gap.index, right));
}

/// Recognition requests queued for one file, for logs. Retries inside the recognizer are not
/// counted here; the recognizer logs each upload.
#[derive(Default)]
struct Tally {
    chunks: usize,
    empty_chunks: usize,
    resends: usize,
    resends_with_words: usize,
    answered: usize,
    /// Seconds of audio queued for recognition, padding included.
    audio: f64,
}

impl Tally {
    fn queued(&mut self, request: &Request) {
        match request.kind {
            RequestKind::Chunk => self.chunks += 1,
            RequestKind::Resend => self.resends += 1,
        }
        self.audio += request.chunk.audio_duration().as_secs_f64();
    }

    fn recognized(&mut self, resent: bool, empty: bool) {
        self.answered += 1;
        match (resent, empty) {
            (false, true) => self.empty_chunks += 1,
            (true, false) => self.resends_with_words += 1,
            _ => {}
        }
    }
}

impl std::fmt::Display for Tally {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} chunk(s), {} without words; {} resend(s), {} with words; {} unanswered (failed \
             or cancelled); {:.1}s of audio queued for recognition, padding included",
            self.chunks,
            self.empty_chunks,
            self.resends,
            self.resends_with_words,
            self.chunks + self.resends - self.answered,
            self.audio
        )
    }
}

/// Audio on its way to the recognizer.
struct Request {
    chunk: AudioChunk,
    /// The unpadded audio in source sample coordinates.
    source: SpeechSpan,
    /// Padding samples before the audio in `chunk.samples`.
    lead: usize,
    kind: RequestKind,
    speech: Vec<SpeechSpan>,
}

/// Why a request is sent.
enum RequestKind {
    /// A chunk cut from detected speech.
    Chunk,
    /// A stretch of a chunk sent again. Never scheduled recursively.
    Resend,
}

fn word_ranges(segments: &[Segment]) -> impl Iterator<Item = (usize, usize)> {
    segments
        .iter()
        .flat_map(|segment| &segment.words)
        .map(|word| (seconds_to_samples(word.start), seconds_to_samples(word.end)))
}

fn validate_parts(chunk: &AudioChunk, parts: &[RecognitionPart]) -> Result<()> {
    let invalid = |reason: &'static str| Error::Recognition {
        index: chunk.index,
        start: chunk.start,
        end: chunk.end,
        source: reason.into(),
    };
    let mut next = chunk.start;
    for part in parts {
        if !part.start.is_finite()
            || part.start.total_cmp(&next).is_ne()
            || !part.end.is_finite()
            || part.end <= part.start
            || !part.lead_in.is_finite()
            || part.lead_in < 0.0
        {
            return Err(invalid("invalid recognition part boundaries"));
        }
        next = part.end;
    }
    if parts.is_empty() || next.total_cmp(&chunk.end).is_ne() {
        return Err(invalid("recognition parts do not cover the request"));
    }
    Ok(())
}

async fn recognize(
    recognizer: &dyn ChunkRecognizer,
    request: Request,
    recover: bool,
) -> (Request, Result<ChunkRecognition, crate::BoxError>) {
    let result = if recover {
        recognizer.recognize_parts(&request.chunk).await
    } else {
        recognizer
            .recognize(&request.chunk)
            .await
            .map(ChunkRecognition::Complete)
    };
    (request, result)
}

fn speech_inside(speech: &[SpeechSpan], region: SpeechSpan) -> impl Iterator<Item = SpeechSpan> {
    speech
        .iter()
        .map(move |span| SpeechSpan {
            start: span.start.max(region.start),
            end: span.end.min(region.end),
        })
        .filter(|span| !span.is_empty())
}

impl Request {
    fn new(
        index: usize,
        source: SpeechSpan,
        audio: &[i16],
        padding: Option<Padding>,
        kind: RequestKind,
        speech: &[SpeechSpan],
    ) -> Self {
        let (samples, lead) = match padding {
            Some(padding) => padding.apply_samples(audio, index as u64),
            None => (audio.to_vec(), 0),
        };
        // A custom segmenter can report a span past EOF. Keep both timestamps
        // and speech coverage within the available PCM, excluding either pad.
        let source = SpeechSpan {
            start: source.start,
            end: source.start + audio.len(),
        };
        let speech = speech_inside(speech, source).collect();
        Self {
            chunk: AudioChunk {
                index,
                start: samples_to_seconds(source.start),
                end: samples_to_seconds(source.end),
                lead_in: samples_to_seconds(lead),
                samples,
            },
            source,
            lead,
            kind,
            speech,
        }
    }

    /// Stretches of this chunk's speech that `segments` (its recognized words) leave
    /// uncovered, where at least `min_gap` samples of speech went unrecognized.
    ///
    /// Each stretch runs from the first to the last uncovered speech between two words. When a
    /// stretch would be the whole chunk (nothing was recognized), resending it unchanged would
    /// give the same answer, so its speech spans go out one by one instead.
    fn missed_speech(&self, segments: &[Segment], min_gap: usize) -> Vec<SpeechSpan> {
        self.uncovered(word_ranges(segments).collect(), min_gap)
    }

    fn recovered(
        &self,
        parts: Vec<RecognitionPart>,
        threshold: Option<Duration>,
    ) -> Result<(Vec<Segment>, Vec<RecognitionGap>)> {
        validate_parts(&self.chunk, &parts)?;
        let meta = ChunkMeta::of(&self.chunk);
        let gap = |start, end| RecognitionGap {
            index: meta.index,
            start,
            end,
            resend: matches!(self.kind, RequestKind::Resend),
        };
        let mut segments = Vec::new();
        let mut gaps = Vec::new();
        let mut accounted = Vec::new();
        for part in parts {
            let bounds = ChunkMeta {
                start: part.start,
                end: part.end,
                lead_in: part.lead_in,
                ..meta
            };
            let interval = SpeechSpan {
                start: seconds_to_samples(part.start),
                end: seconds_to_samples(part.end),
            };
            if let Some(answer) = part.recognition {
                let recognized = bounds.recognized(answer);
                if recognized.timed && !recognized.segments.is_empty() {
                    accounted.extend(word_ranges(&recognized.segments));
                } else {
                    accounted.push((interval.start, interval.end));
                }
                segments.extend(recognized.segments.into_iter().map(|s| (meta.index, s)));
            } else {
                for span in speech_inside(&self.speech, interval) {
                    gaps.push(gap(
                        samples_to_seconds(span.start),
                        samples_to_seconds(span.end),
                    ));
                }
                accounted.push((interval.start, interval.end));
            }
        }
        if let Some(min_gap) = threshold {
            for region in self.uncovered(accounted, duration_to_samples(min_gap)) {
                let start = samples_to_seconds(region.start);
                let end = samples_to_seconds(region.end);
                split_at_gap(&mut segments, &ChunkMeta { start, end, ..meta });
                gaps.push(gap(start, end));
            }
        }
        gaps.sort_by(|a, b| a.start.total_cmp(&b.start));
        Ok((
            segments.into_iter().map(|(_, segment)| segment).collect(),
            gaps,
        ))
    }

    fn uncovered(&self, mut words: Vec<(usize, usize)>, min_gap: usize) -> Vec<SpeechSpan> {
        words.sort_unstable();
        let first = self.source.start;
        let last = self.source.end;

        // Gaps between recognized words, chunk edges included.
        let mut gaps = Vec::new();
        let mut covered_to = first;
        for (start, end) in words {
            if start > covered_to {
                gaps.push(SpeechSpan {
                    start: covered_to,
                    end: start.min(last),
                });
            }
            covered_to = covered_to.max(end);
        }
        if covered_to < last {
            gaps.push(SpeechSpan {
                start: covered_to,
                end: last,
            });
        }

        let mut missed = Vec::new();
        for gap in gaps {
            let parts: Vec<_> = speech_inside(&self.speech, gap).collect();
            let (Some(head), Some(tail)) = (parts.first(), parts.last()) else {
                continue;
            };
            if parts.iter().map(SpeechSpan::len).sum::<usize>() < min_gap {
                continue;
            }
            let stretch = SpeechSpan {
                start: head.start,
                end: tail.end,
            };
            if stretch.start <= first && stretch.end >= last {
                if parts.len() > 1 {
                    missed.extend(parts.into_iter().filter(|part| part.len() >= min_gap));
                }
            } else {
                missed.push(stretch);
            }
        }
        missed
    }

    /// A request for `region` (source samples within this chunk), padded like the chunk.
    fn resend(&self, region: SpeechSpan, padding: Option<Padding>) -> Request {
        let start = region.start.clamp(self.source.start, self.source.end);
        let end = region.end.clamp(start, self.source.end);
        let offset = self.lead + (start - self.source.start);
        let audio = &self.chunk.samples[offset..offset + (end - start)];
        Self::new(
            self.chunk.index,
            SpeechSpan { start, end },
            audio,
            padding,
            RequestKind::Resend,
            &self.speech,
        )
    }
}

#[derive(Debug, Clone, Copy)]
struct ChunkMeta {
    index: usize,
    start: f64,
    end: f64,
    lead_in: f64,
}

impl ChunkMeta {
    fn of(chunk: &AudioChunk) -> Self {
        Self {
            index: chunk.index,
            start: chunk.start,
            end: chunk.end,
            lead_in: chunk.lead_in,
        }
    }

    fn source_time(&self, seconds_in_chunk: f64) -> f64 {
        (self.start + seconds_in_chunk - self.lead_in).clamp(self.start, self.end)
    }

    fn map_words(&self, words: Vec<Word>) -> Vec<Word> {
        words
            .into_iter()
            .filter_map(|word| {
                if !(word.start.is_finite() && word.end.is_finite()) || word.end < word.start {
                    return None;
                }
                let start = self.source_time(word.start);
                let end = self.source_time(word.end);
                if !(start.is_finite() && end.is_finite()) || end < start {
                    return None;
                }
                let confidence = word.confidence.filter(|confidence| {
                    confidence.is_finite() && (0.0..=1.0).contains(confidence)
                });
                Some(Word {
                    start,
                    end,
                    confidence,
                    ..word
                })
            })
            .collect()
    }

    /// One segment per utterance, bounded by its words, when every utterance has word
    /// timings; otherwise a single segment spanning the chunk.
    fn recognized(self, recognition: Recognition) -> Recognized {
        let mut utterances: Vec<(String, Vec<Word>)> = recognition
            .utterances
            .into_iter()
            .filter_map(|utterance| {
                let text = utterance.text.trim();
                (!text.is_empty()).then(|| (text.to_owned(), self.map_words(utterance.words)))
            })
            .collect();
        if utterances
            .iter()
            .flat_map(|(_, w)| w)
            .any(|w| timestamp_millis(w.start) >= timestamp_millis(w.end))
        {
            // Reserve space for words clipped to the same edge, including those in
            // different utterances. Never extend the recording to fit a subtitle.
            Word::fit(
                utterances.iter_mut().flat_map(|(_, words)| words),
                self.start,
                self.end,
            );
        }
        if utterances.is_empty() {
            return Recognized {
                segments: Vec::new(),
                timed: true,
            };
        }
        if utterances.iter().all(|(_, words)| !words.is_empty()) {
            let segments = utterances
                .into_iter()
                .map(|(text, words)| {
                    let start = words.iter().map(|w| w.start).fold(f64::INFINITY, f64::min);
                    let end = words.iter().map(|w| w.end).fold(start, f64::max);
                    Segment {
                        start,
                        end,
                        text,
                        words,
                    }
                })
                .collect();
            return Recognized {
                segments,
                timed: true,
            };
        }
        let mut text = String::new();
        let mut words = Vec::new();
        for (utterance_text, utterance_words) in utterances {
            if !text.is_empty() {
                text.push(' ');
            }
            text.push_str(&utterance_text);
            words.extend(utterance_words);
        }
        let segment = Segment {
            start: self.start,
            end: self.end,
            text,
            words,
        };
        Recognized {
            segments: vec![segment],
            timed: false,
        }
    }
}

/// The segments recognized in a chunk.
#[derive(Debug, PartialEq)]
struct Recognized {
    segments: Vec<Segment>,
    /// Whether word timings show what was recognized where, so skipped speech can be found.
    /// Also true when nothing was recognized.
    timed: bool,
}

enum Produced {
    Decoder(DecoderGuard),
    Decoded(f64),
    Chunk(Box<Request>),
    Segmented(usize),
}

/// Runs on a blocking thread: decode → segment → cut chunks.
struct Producer {
    decoder: Decoder,
    path: PathBuf,
    segmenter: Arc<dyn Segmenter>,
    chunker: Chunker,
    tx: mpsc::Sender<Produced>,
}

const BLOCK_SAMPLES: usize = SAMPLE_RATE as usize; // one second

impl Producer {
    fn run(mut self) -> Result<()> {
        let mut session = self.segmenter.begin()?;
        let mut reader = self.decoder.open(&self.path)?;
        let mut block = Vec::with_capacity(BLOCK_SAMPLES);
        let mut floats = Vec::with_capacity(BLOCK_SAMPLES);
        let mut spans = Vec::new();
        let mut decoded = 0;
        // Wait for room in the channel, so only a few chunks' audio is ever waiting.
        let send = |message| self.tx.blocking_send(message).map_err(|_| Error::Cancelled);
        send(Produced::Decoder(reader.guard()))?;
        let send_chunk = |request| send(Produced::Chunk(Box::new(request)));
        while reader.read(&mut block, BLOCK_SAMPLES)? > 0 {
            decoded += block.len();
            self.chunker.add_audio(&block);
            floats.clear();
            floats.extend(block.iter().copied().map(sample_to_f32));
            session.push(&floats, &mut spans)?;
            self.chunker.cut(spans.drain(..), send_chunk)?;
            send(Produced::Decoded(samples_to_seconds(decoded)))?;
            if let Some(request) = self.chunker.advance(session.retain_from()) {
                send_chunk(request)?;
            }
        }

        session.finish(&mut spans)?;
        self.chunker.cut(spans.drain(..), send_chunk)?;
        if let Some(request) = self.chunker.finish() {
            send_chunk(request)?;
        }
        send(Produced::Segmented(self.chunker.chunks))
    }
}

/// Cuts speech spans into padded requests, merging consecutive spans when configured, and
/// keeps the decoded audio that requests still to come need.
struct Chunker {
    max_len: usize,
    padding: Option<Padding>,
    merger: Option<Merger>,
    pcm: PcmWindow,
    /// Chunks cut so far.
    chunks: usize,
}

impl Chunker {
    fn new(max_len: usize, merge: bool, padding: Option<Padding>) -> Self {
        Self {
            max_len,
            padding,
            merger: merge.then(|| Merger::new(max_len)),
            pcm: PcmWindow::default(),
            chunks: 0,
        }
    }

    fn add_audio(&mut self, samples: &[i16]) {
        self.pcm.samples.extend_from_slice(samples);
    }

    /// Cuts `spans` into requests and passes each to `send` before cutting the next, so a full
    /// channel holds back the audio still to be padded. A chunk the merger is still growing
    /// waits for later spans or [`Self::finish`].
    fn cut(
        &mut self,
        spans: impl Iterator<Item = SpeechSpan>,
        mut send: impl FnMut(Request) -> Result<()>,
    ) -> Result<()> {
        for span in spans {
            // Segmenters should respect the limit; split defensively if one does not.
            let mut start = span.start;
            while start < span.end {
                let piece = SpeechSpan {
                    start,
                    end: (start + self.max_len).min(span.end),
                };
                start = piece.end;
                let group = match &mut self.merger {
                    Some(merger) => merger.push(piece),
                    None => Some(SpeechGroup::single(piece)),
                };
                if let Some(group) = group {
                    send(self.request(&group))?;
                }
            }
        }
        Ok(())
    }

    /// The request for the chunk the merger was still growing when the recording ended.
    fn finish(&mut self) -> Option<Request> {
        let group = self.merger.as_mut()?.finish()?;
        Some(self.request(&group))
    }

    /// Flush a group that cannot grow before discarding the audio it needs.
    fn advance(&mut self, sample: usize) -> Option<Request> {
        let finished = self
            .merger
            .as_mut()
            .and_then(|merger| merger.advance(sample));
        let request = finished.map(|group| self.request(&group));
        let keep = self
            .merger
            .as_ref()
            .and_then(Merger::retain_from)
            .map_or(sample, |start| start.min(sample));
        self.pcm.discard_before(keep);
        request
    }

    /// The request for the merged interval and its individual speech spans.
    fn request(&mut self, group: &SpeechGroup) -> Request {
        let index = self.chunks;
        self.chunks += 1;
        Request::new(
            index,
            group.span,
            self.pcm.slice(group.span),
            self.padding,
            RequestKind::Chunk,
            &group.parts,
        )
    }
}

/// Decoded samples from `offset` onwards.
#[derive(Default)]
struct PcmWindow {
    offset: usize,
    samples: Vec<i16>,
}

impl PcmWindow {
    fn slice(&self, span: SpeechSpan) -> &[i16] {
        debug_assert!(
            span.start >= self.offset,
            "span starts before retained audio"
        );
        let start = span
            .start
            .saturating_sub(self.offset)
            .min(self.samples.len());
        let end = span.end.saturating_sub(self.offset).min(self.samples.len());
        &self.samples[start..end.max(start)]
    }

    fn discard_before(&mut self, sample: usize) {
        let droppable = sample.saturating_sub(self.offset).min(self.samples.len());
        // Drain in large steps to keep this linear overall.
        if droppable >= SAMPLE_RATE as usize * 10 || droppable == self.samples.len() {
            self.samples.drain(..droppable);
            self.offset += droppable;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BoxError, Utterance};

    #[test]
    fn unresolved_coverage_excludes_pauses_and_counts_shared_time_once() {
        let gap = |start, end| RecognitionGap {
            index: 0,
            start,
            end,
            resend: true,
        };
        let result = Recovery {
            speech: vec![span(0, 16_000), span(80_000, 96_000)],
            gaps: vec![gap(0.75, 5.5), gap(0.5, 0.9)],
        }
        .finish(Vec::new());
        assert_eq!(result.speech_duration, Duration::from_secs(2));
        assert_eq!(result.unresolved_duration, Duration::from_secs(1));
    }

    struct NoopRecognizer;

    #[async_trait::async_trait]
    impl ChunkRecognizer for NoopRecognizer {
        async fn recognize(&self, _chunk: &AudioChunk) -> Result<Recognition, BoxError> {
            Ok(Recognition::default())
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn recognition_failure_interrupts_stalled_decoding() {
        use std::os::unix::fs::PermissionsExt;

        struct FailAfterRead(Arc<tokio::sync::Notify>);

        #[async_trait::async_trait]
        impl ChunkRecognizer for FailAfterRead {
            async fn recognize(&self, _: &AudioChunk) -> Result<Recognition, BoxError> {
                self.0.notified().await;
                Err("recognizer failed".into())
            }
        }

        // One sample starts recognition. Stall with stdout open, then try
        // closing it first so the producer instead stalls waiting for exit.
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("decoder");
        for close in ["", "exec 1>&- 2>&-"] {
            std::fs::write(
                &script,
                format!("#!/bin/sh\nprintf '\\001\\000'\n{close}\nexec sleep 5\n"),
            )
            .unwrap();
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
            let decoded = Arc::new(tokio::sync::Notify::new());
            let engine = ChunkedTranscriber::new(
                crate::segment::FixedWindows::new(samples_to_duration(1)).unwrap(),
                FailAfterRead(decoded.clone()),
                ChunkOptions {
                    padding: None,
                    max_in_flight: Some(2),
                    ..Default::default()
                },
            )
            .unwrap()
            .with_decoder(Decoder::new(&script, "false"));
            let progress = |event| {
                if matches!(event, TranscribeEvent::Decoded { .. }) {
                    decoded.notify_one();
                }
            };
            let result = tokio::time::timeout(
                Duration::from_secs(2),
                engine.transcribe(Path::new("input"), &progress),
            )
            .await
            .expect("recognition failure waited for the decoder");
            assert!(matches!(result, Err(Error::Recognition { .. })));
        }
    }

    struct UntimedRecognizer;

    #[async_trait::async_trait]
    impl ChunkRecognizer for UntimedRecognizer {
        async fn recognize(&self, _chunk: &AudioChunk) -> Result<Recognition, BoxError> {
            Ok(Recognition::text("speech without word timings"))
        }

        fn word_timings(&self) -> bool {
            false
        }
    }

    #[test]
    fn gap_resends_require_word_timings_even_through_arc() {
        let segmenter = crate::segment::FixedWindows::new(Duration::from_secs(15)).unwrap();
        let recognizer: Arc<dyn ChunkRecognizer> = Arc::new(UntimedRecognizer);
        assert!(!recognizer.word_timings());
        let options = ChunkOptions {
            resend_gaps: Some(Duration::from_secs(1)),
            ..ChunkOptions::default()
        };
        let error = ChunkedTranscriber::new(segmenter, recognizer, options).unwrap_err();
        assert!(matches!(error, Error::Config(_)));
        assert!(error.to_string().contains("gap resends require"));
    }

    #[test]
    fn untimed_recognizer_is_accepted_with_gap_resends_disabled() {
        let segmenter = crate::segment::FixedWindows::new(Duration::from_secs(15)).unwrap();
        ChunkedTranscriber::new(segmenter, UntimedRecognizer, ChunkOptions::default()).unwrap();
    }

    #[test]
    fn recognizers_supply_word_timings_by_default() {
        let segmenter = crate::segment::FixedWindows::new(Duration::from_secs(15)).unwrap();
        assert!(NoopRecognizer.word_timings());
        ChunkedTranscriber::new(segmenter, NoopRecognizer, ChunkOptions::default()).unwrap();
    }

    /// Accepts up to its duration of audio per request.
    struct LimitedRecognizer(Duration);

    #[async_trait::async_trait]
    impl ChunkRecognizer for LimitedRecognizer {
        async fn recognize(&self, _chunk: &AudioChunk) -> Result<Recognition, BoxError> {
            Ok(Recognition::default())
        }

        fn max_audio_duration(&self) -> Option<Duration> {
            Some(self.0)
        }
    }

    fn word(start: f64, end: f64, text: &str) -> Word {
        Word {
            start,
            end,
            text: text.into(),
            confidence: None,
        }
    }

    async fn transcribe_gaps(recognizer: impl ChunkRecognizer + 'static) -> Vec<Segment> {
        let duration = Duration::from_secs(3);
        let opts = ChunkOptions {
            padding: None,
            max_chunk: duration,
            max_in_flight: Some(1),
            resend_gaps: Some(Duration::from_millis(500)),
            ..Default::default()
        };
        let pipe = ChunkedTranscriber::new(
            crate::segment::FixedWindows::new(duration).unwrap(),
            recognizer,
            opts,
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("speech.wav");
        std::fs::write(&path, request(0, 3 * S, 0, &[]).chunk.wav_bytes()).unwrap();
        pipe.transcribe(&path, &crate::NoProgress).await.unwrap()
    }

    #[tokio::test]
    async fn recovered_words_go_inside_their_utterance() {
        struct Gap(bool);
        #[async_trait::async_trait]
        impl ChunkRecognizer for Gap {
            async fn recognize(&self, chunk: &AudioChunk) -> Result<Recognition, BoxError> {
                let u = if chunk.start == 0.0 {
                    Utterance {
                        text: "A, B!".into(),
                        words: vec![word(0., 0.4, "A"), word(2.5, 2.8, "B")],
                    }
                } else {
                    Utterance {
                        text: "middle".into(),
                        words: if self.0 {
                            vec![word(0., 2., "middle")]
                        } else {
                            vec![]
                        },
                    }
                };
                Ok(Recognition {
                    utterances: vec![u],
                })
            }
        }
        for timed in [true, false] {
            let s = transcribe_gaps(Gap(timed)).await;
            assert_eq!(
                s.iter().map(|s| s.text.as_str()).collect::<Vec<_>>(),
                ["A,", "middle", "B!"]
            );
            assert!(s.windows(2).all(|x| x[0].end <= x[1].start));
            if timed {
                assert_eq!(
                    s.iter()
                        .flat_map(|s| &s.words)
                        .map(|w| w.text.as_str())
                        .collect::<Vec<_>>(),
                    ["A", "middle", "B"]
                );
            }
        }
    }

    #[tokio::test]
    async fn recovered_words_keep_standalone_marks_with_their_timed_word() {
        struct Gap;
        #[async_trait::async_trait]
        impl ChunkRecognizer for Gap {
            async fn recognize(&self, chunk: &AudioChunk) -> Result<Recognition, BoxError> {
                if chunk.start > 0.0 {
                    return Ok(Recognition::text("وسط"));
                }
                Ok(Recognition {
                    utterances: vec![Utterance {
                        text: "أ َ ب".into(),
                        words: vec![word(0., 0.4, "أ َ"), word(2.5, 2.8, "ب")],
                    }],
                })
            }
        }
        let segments = transcribe_gaps(Gap).await;
        assert_eq!(
            segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>(),
            ["أ َ", "وسط", "ب"]
        );
        assert_eq!(segments[0].text, segments[0].words[0].text);
        assert_eq!(segments[2].text, segments[2].words[0].text);
    }

    #[test]
    fn padded_words_keep_visible_times_across_utterances() {
        let output = META.recognized(Recognition {
            utterances: (0..10)
                .map(|i| {
                    let t = if i < 5 { 0.1 } else { 11.2 };
                    Utterance {
                        text: "a".into(),
                        words: vec![word(t, t + 0.01, "a")],
                    }
                })
                .collect(),
        });
        assert_eq!(output.segments.len(), 10);
        assert!(output.segments.iter().all(|s| s.start >= META.start
            && s.end <= META.end
            && (s.end * 1000.).round() > (s.start * 1000.).round()));
        assert!(output.segments.windows(2).all(|w| w[0].end <= w[1].start));
    }

    #[tokio::test]
    async fn retry_concurrency_respects_chunk_limit() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        #[derive(Default)]
        struct Gaps {
            active: AtomicUsize,
            peak: AtomicUsize,
            calls: AtomicUsize,
        }
        #[async_trait::async_trait]
        impl ChunkRecognizer for Gaps {
            async fn recognize(&self, c: &AudioChunk) -> Result<Recognition, BoxError> {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if c.end - c.start < 2.9 {
                    let n = self.active.fetch_add(1, Ordering::SeqCst) + 1;
                    self.peak.fetch_max(n, Ordering::SeqCst);
                    tokio::task::yield_now().await;
                    self.active.fetch_sub(1, Ordering::SeqCst);
                    return Ok(Recognition::text("middle"));
                }
                Ok(Recognition {
                    utterances: vec![Utterance {
                        text: "A B C D".into(),
                        words: vec![
                            word(0., 0.1, "A"),
                            word(1., 1.1, "B"),
                            word(2., 2.1, "C"),
                            word(2.9, 3., "D"),
                        ],
                    }],
                })
            }
        }
        let rec = Arc::new(Gaps::default());
        let s = transcribe_gaps(rec.clone()).await;
        assert_eq!(rec.calls.load(Ordering::SeqCst), 4);
        assert_eq!(rec.peak.load(Ordering::SeqCst), 1);
        assert_eq!(s.len(), 7);
    }

    const META: ChunkMeta = ChunkMeta {
        index: 0,
        start: 10.0,
        end: 20.0,
        lead_in: 1.0,
    };

    #[test]
    fn utterances_with_words_become_tight_segments() {
        let recognition = Recognition {
            utterances: vec![
                Utterance {
                    text: " first part ".into(),
                    // Times are relative to the padded audio: 1s of lead-in.
                    words: vec![word(1.5, 2.0, "first"), word(2.1, 2.6, "part")],
                },
                Utterance::default(),
                Utterance {
                    text: "second".into(),
                    words: vec![word(7.0, 7.4, "second")],
                },
            ],
        };
        let segments = META.recognized(recognition).segments;
        assert_eq!(segments.len(), 2);
        assert_eq!((segments[0].start, segments[0].end), (10.5, 11.6));
        assert_eq!(segments[0].text, "first part");
        assert_eq!((segments[1].start, segments[1].end), (16.0, 16.4));
    }

    #[test]
    fn missing_timings_fall_back_to_one_chunk_segment() {
        let recognition = Recognition {
            utterances: vec![
                Utterance {
                    text: "timed".into(),
                    words: vec![word(1.0, 1.5, "timed")],
                },
                Utterance {
                    text: "untimed".into(),
                    words: vec![],
                },
            ],
        };
        let segments = META.recognized(recognition).segments;
        assert_eq!(segments.len(), 1);
        assert_eq!((segments[0].start, segments[0].end), (10.0, 20.0));
        assert_eq!(segments[0].text, "timed untimed");
        assert_eq!(segments[0].words.len(), 1);
        assert_eq!(
            META.recognized(Recognition::text("  ")),
            Recognized {
                segments: vec![],
                timed: true
            }
        );
    }

    #[test]
    fn invalid_word_timings_are_dropped_and_confidence_is_sanitized() {
        let mut out_of_range = word(1.0, 1.5, "bad confidence");
        out_of_range.confidence = Some(1.1);
        let mut non_finite_confidence = word(2.0, 2.5, "non-finite confidence");
        non_finite_confidence.confidence = Some(f32::NAN);
        let mut valid = word(3.0, 3.5, "valid");
        valid.confidence = Some(0.75);
        let words = META.map_words(vec![
            word(f64::NAN, 1.0, "nan start"),
            word(1.0, f64::INFINITY, "infinite end"),
            word(2.0, 1.0, "reversed"),
            out_of_range,
            non_finite_confidence,
            valid,
        ]);
        assert_eq!(words.len(), 3);
        assert_eq!(words[0].text, "bad confidence");
        assert_eq!(words[0].confidence, None);
        assert_eq!(words[1].text, "non-finite confidence");
        assert_eq!(words[1].confidence, None);
        assert_eq!(words[2].text, "valid");
        assert_eq!(words[2].confidence, Some(0.75));
    }

    #[test]
    fn utterances_with_only_invalid_words_use_chunk_fallback() {
        let recognized = META.recognized(Recognition {
            utterances: vec![Utterance {
                text: "invalid timings".into(),
                words: vec![word(f64::NAN, 1.0, "invalid")],
            }],
        });
        assert_eq!(
            recognized,
            Recognized {
                segments: vec![Segment::new(10.0, 20.0, "invalid timings")],
                timed: false
            }
        );
    }

    const S: usize = SAMPLE_RATE as usize;

    /// A chunk of `len` samples starting at source sample `first`, padded with `lead` zeros on
    /// each side; sample values count up from 1 so slices are recognizable.
    fn request(first: usize, len: usize, lead: usize, speech: &[(usize, usize)]) -> Request {
        let audio: Vec<_> = (1..=len).map(|i| i as i16).collect();
        Request::new(
            3,
            span(first, first + len),
            &audio,
            Some(Padding::silence(samples_to_duration(lead))),
            RequestKind::Chunk,
            &speech
                .iter()
                .map(|&(start, end)| SpeechSpan { start, end })
                .collect::<Vec<_>>(),
        )
    }

    /// A segment holding one word per `(start, end)`, in seconds.
    fn words(spans: &[(f64, f64)]) -> Vec<Segment> {
        vec![Segment {
            start: spans[0].0,
            end: spans[spans.len() - 1].1,
            text: "x".into(),
            words: spans.iter().map(|&(s, e)| word(s, e, "x")).collect(),
        }]
    }

    fn span(start: usize, end: usize) -> SpeechSpan {
        SpeechSpan { start, end }
    }

    fn part(start: f64, end: f64, recognition: Option<Recognition>) -> RecognitionPart {
        RecognitionPart {
            start,
            end,
            lead_in: 0.0,
            recognition,
        }
    }

    #[test]
    fn missing_parts_report_only_detected_speech_and_keep_confirmed_silence() {
        let merged = request(0, 10 * S, 0, &[(0, 2 * S), (8 * S, 10 * S)]);
        let threshold = Some(Duration::from_secs(1));
        let parts = vec![
            part(0., 2., Some(Recognition::text("first"))),
            part(2., 6., None),
            part(6., 10., Some(Recognition::default())),
        ];
        let (segments, gaps) = merged.recovered(parts, threshold).unwrap();
        assert_eq!(gaps, []);
        assert_eq!(segments[0].text, "first");
        let parts = vec![
            part(0., 1., Some(Recognition::text("first"))),
            part(1., 9., None),
            part(9., 10., Some(Recognition::text("last"))),
        ];
        let (_, gaps) = merged.recovered(parts, threshold).unwrap();
        assert_eq!(
            gaps.iter().map(|g| (g.start, g.end)).collect::<Vec<_>>(),
            [(1., 2.), (8., 9.)]
        );
        let result = Recovery {
            speech: merged.speech,
            gaps,
        }
        .finish(Vec::new());
        assert_eq!(result.speech_duration, Duration::from_secs(4));
        assert_eq!(result.unresolved_duration, Duration::from_secs(2));
    }

    #[test]
    fn custom_spans_and_resends_stay_within_real_audio() {
        let source = span(S, 5 * S);
        let request = Request::new(
            3,
            source,
            &vec![0; 2 * S],
            Some(Padding::silence(Duration::from_secs(1))),
            RequestKind::Chunk,
            &[source],
        );
        assert_eq!((request.chunk.start, request.chunk.end), (1., 3.));
        assert_eq!(request.speech, [span(S, 3 * S)]);
        let resend = request.resend(span(2 * S, 4 * S), None);
        assert_eq!(resend.speech, [span(2 * S, 3 * S)]);
        assert_eq!(resend.chunk.samples.len(), S);
    }

    #[test]
    fn malformed_recognition_parts_report_the_failing_chunk() {
        let request = request(S, 2 * S, 0, &[(S, 3 * S)]);
        for parts in [
            vec![],
            vec![part(0., 3., None)],
            vec![part(1., 2., None)],
            vec![part(1., 1., None), part(1., 3., None)],
            vec![part(1., 1.5, None), part(2., 3., None)],
            vec![part(1., f64::NAN, None)],
            vec![RecognitionPart {
                lead_in: -1.,
                ..part(1., 3., None)
            }],
            vec![RecognitionPart {
                lead_in: f64::INFINITY,
                ..part(1., 3., None)
            }],
        ] {
            let error = request.recovered(parts, None).unwrap_err();
            assert!(matches!(
                error,
                Error::Recognition {
                    index: 3,
                    start: 1.,
                    end: 3.,
                    ..
                }
            ));
        }
    }

    #[tokio::test]
    async fn gap_recovery_rejects_skip_before_decoding() {
        let engine = ChunkedTranscriber::new(
            crate::segment::FixedWindows::new(Duration::from_secs(3)).unwrap(),
            NoopRecognizer,
            ChunkOptions {
                on_error: OnChunkError::Skip,
                ..Default::default()
            },
        )
        .unwrap();
        let error = engine
            .transcribe_with_gaps(Path::new("unused"), &crate::NoProgress)
            .await
            .unwrap_err();
        assert!(matches!(error, Error::Config(_)));
    }

    #[test]
    fn finds_speech_the_recognizer_skipped() {
        // One span of 10s starting at 100s; words stop at 103s.
        let single = request(100 * S, 10 * S, 0, &[(100 * S, 110 * S)]);
        let recognized = words(&[(100.2, 101.0), (101.0, 103.0)]);
        assert_eq!(
            single.missed_speech(&recognized, S),
            [span(103 * S, 110 * S)]
        );
        // Gaps shorter than the threshold are left alone.
        assert_eq!(single.missed_speech(&recognized, 8 * S), []);
        let covered = words(&[(100.0, 104.5), (105.0, 109.5)]);
        assert_eq!(single.missed_speech(&covered, S), Vec::<SpeechSpan>::new());
        // Nothing recognized in a single span: resending it would repeat the request.
        assert_eq!(single.missed_speech(&[], S), Vec::<SpeechSpan>::new());

        // Merged chunk 0–8s with speech at 0–1s, 2–4s and 6–8s; words cover the first span.
        let merged = request(0, 8 * S, 0, &[(0, S), (2 * S, 4 * S), (6 * S, 8 * S)]);
        // The stretch starts where the words stop, inside the first span.
        assert_eq!(
            merged.missed_speech(&words(&[(0.1, 0.9)]), S),
            [span(9 * S / 10, 8 * S)]
        );
        // Silence between spans does not count: 1–2s and 4–6s hold no speech.
        let tail_only = words(&[(0.0, 4.0), (6.0, 8.0)]);
        assert_eq!(
            merged.missed_speech(&tail_only, S / 2),
            Vec::<SpeechSpan>::new()
        );
        // Nothing recognized: each span long enough goes out on its own.
        assert_eq!(
            merged.missed_speech(&[], S + 1),
            [span(2 * S, 4 * S), span(6 * S, 8 * S)]
        );
    }

    #[test]
    fn tallies_requests_for_the_log() {
        let half_second = Padding::silence(Duration::from_millis(500));
        let chunk = request(0, 4 * S, S / 2, &[(0, 4 * S)]);
        let resend = chunk.resend(span(S, 3 * S), Some(half_second));
        let mut tally = Tally::default();
        tally.queued(&chunk);
        tally.queued(&resend);
        tally.recognized(false, true);
        assert_eq!(
            tally.to_string(),
            "1 chunk(s), 1 without words; 1 resend(s), 0 with words; 1 unanswered (failed or \
             cancelled); 8.0s of audio queued for recognition, padding included"
        );
        tally.recognized(true, false);
        assert!(
            tally
                .to_string()
                .contains("1 resend(s), 1 with words; 0 unanswered")
        );
    }

    #[test]
    fn resends_a_padded_slice_of_the_chunk() {
        let chunk = request(50 * S, 4 * S, 100, &[(50 * S, 54 * S)]);
        let half_second = Padding::silence(Duration::from_millis(500));
        let resend = chunk.resend(span(51 * S, 53 * S), Some(half_second));
        assert_eq!(resend.chunk.index, 3);
        assert!((resend.chunk.start - 51.0).abs() < 1e-9);
        assert!((resend.chunk.end - 53.0).abs() < 1e-9);
        assert_eq!(resend.lead, S / 2);
        assert!((resend.chunk.lead_in - 0.5).abs() < 1e-9);
        assert_eq!(resend.chunk.samples.len(), 3 * S);
        // The audio is the original chunk's 1s–3s.
        assert_eq!(resend.chunk.samples[S / 2], (S + 1) as i16);
        assert_eq!(resend.chunk.samples[S / 2 + 2 * S - 1], (3 * S) as i16);
        assert!(matches!(resend.kind, RequestKind::Resend));
        // Regions reaching past the chunk are clamped to it.
        let clamped = chunk.resend(span(53 * S, 60 * S), None);
        assert_eq!(clamped.chunk.samples.len(), S);
    }

    #[test]
    fn silence_flushes_a_merged_request_with_the_original_speech_spans() {
        let mut chunker = Chunker::new(10, true, None);
        chunker.add_audio(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        let speech = [span(1, 3), span(5, 7)];
        chunker
            .cut(speech.into_iter(), |_| panic!("group still has room"))
            .unwrap();
        assert!(chunker.advance(10).is_none());
        let request = chunker.advance(11).unwrap();
        assert_eq!(request.chunk.samples, [1, 2, 3, 4, 5, 6]);
        assert_eq!(request.missed_speech(&[], 1), speech);
        assert!(chunker.finish().is_none());
    }

    #[test]
    fn cutting_stops_at_the_first_request_that_cannot_be_sent() {
        // One second of audio in 1ms chunks would be a thousand padded requests.
        let half_second = Padding::silence(Duration::from_millis(500));
        let mut chunker = Chunker::new(S / 1000, false, Some(half_second));
        chunker.add_audio(&vec![0; S]);
        let mut sent = 0;
        let result = chunker.cut(std::iter::once(span(0, S)), |_| {
            sent += 1;
            Err(Error::Cancelled)
        });
        assert!(matches!(result, Err(Error::Cancelled)));
        assert_eq!((sent, chunker.chunks), (1, 1));
    }

    #[test]
    fn rejects_chunk_limit_below_one_sample() {
        let segmenter = crate::segment::FixedWindows::new(Duration::from_secs(1)).unwrap();
        let error = ChunkedTranscriber::new(
            segmenter,
            NoopRecognizer,
            ChunkOptions {
                max_chunk: Duration::from_micros(1),
                ..ChunkOptions::default()
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("at least one sample"));
    }

    #[test]
    fn rejects_padding_too_long_to_double() {
        let segmenter = crate::segment::FixedWindows::new(Duration::from_secs(15)).unwrap();
        let error = ChunkedTranscriber::new(
            segmenter,
            LimitedRecognizer(Duration::from_mins(1)),
            ChunkOptions {
                padding: Some(Padding::silence(Duration::MAX)),
                ..ChunkOptions::default()
            },
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("exceed the recognizer's"),
            "{error}"
        );
    }

    #[test]
    fn checks_the_limit_against_the_samples_sent() {
        let segmenter = crate::segment::FixedWindows::new(Duration::from_secs(399)).unwrap();
        // 6,399,999 samples.
        let limit = Duration::from_nanos(399_999_937_500);
        let options = |padding| ChunkOptions {
            max_chunk: Duration::from_secs(399),
            padding: Some(Padding::silence(padding)),
            ..ChunkOptions::default()
        };
        // 7,999.5 samples of padding: the durations add up to the limit, but the padding rounds
        // up to 8,000 samples on each side.
        let rounded_up = options(Duration::from_nanos(499_968_750));
        assert_eq!(rounded_up.longest_request(), Duration::from_secs(400));
        let error =
            ChunkedTranscriber::new(segmenter, LimitedRecognizer(limit), rounded_up).unwrap_err();
        assert!(
            error.to_string().contains("400s in whole samples"),
            "{error}"
        );
        // 7,999 samples on each side fit.
        let fits = options(Duration::from_nanos(499_937_500));
        assert_eq!(fits.longest_request(), Duration::from_micros(399_999_875));
        ChunkedTranscriber::new(segmenter, LimitedRecognizer(limit), fits).unwrap();
    }
}
