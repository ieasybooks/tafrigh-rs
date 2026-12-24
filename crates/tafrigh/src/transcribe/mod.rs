//! Producing timed text from media files or existing captions.

mod chunked;

use std::path::Path;
use std::time::Duration;

use async_trait::async_trait;

pub use chunked::{ChunkOptions, ChunkedTranscriber, OnChunkError};

use crate::audio::AudioChunk;
use crate::event::{Progress, TranscribeEvent};
use crate::source::{MediaItem, YtDlp};
use crate::{BoxError, Result, Segment, Word};

/// Anything that turns a media file into timed text.
///
/// Implemented by [`ChunkedTranscriber`] for chunk-at-a-time recognizers. An engine that
/// consumes whole files and segments them itself can implement it directly.
#[async_trait]
pub trait Transcriber: Send + Sync {
    /// Transcribes `media`, reporting progress along the way. Segments are in time order.
    ///
    /// Report [`TranscribeEvent::ChunkSkipped`] for each chunk that failed without
    /// aborting the file so the pipeline can mark its outputs incomplete.
    ///
    /// The pipeline starts decoding the next item when this reports
    /// [`TranscribeEvent::Segmented`], so an implementation that never reports it processes
    /// items one at a time.
    async fn transcribe(
        &self,
        media: &Path,
        progress: &dyn Progress<TranscribeEvent>,
    ) -> Result<Vec<Segment>>;
}

/// Retrieves existing captions from URLs without downloading or recognizing audio.
///
/// Providers own URL validation, track selection and caption parsing. The pipeline supplies
/// its configured yt-dlp client so executable, arguments and metadata settings stay shared.
#[async_trait]
pub trait CaptionProvider: Send + Sync {
    /// Resolves a URL into remote items, in their intended processing order.
    async fn resolve(&self, url: &str, ytdlp: &YtDlp) -> Result<Vec<MediaItem>>;

    /// Fetches an item's captions as segments in time order.
    /// Missing captions fail the item; providers must not fall back to audio recognition.
    async fn fetch(&self, item: &MediaItem, ytdlp: &YtDlp) -> Result<Vec<Segment>>;
}

/// Recognizes one chunk of audio at a time, e.g. a cloud speech API.
#[async_trait]
pub trait ChunkRecognizer: Send + Sync {
    /// Recognizes `chunk`. Word times in the result are relative to the start of
    /// `chunk.samples` (padding included). Implementations handle their own retries.
    async fn recognize(&self, chunk: &AudioChunk) -> Result<Recognition, BoxError>;

    /// Recognize a request for [`ChunkedTranscriber::transcribe_with_gaps`].
    /// The parts must partition the unpadded source interval, in order. A missing
    /// part denotes a local recognition failure. Systemic errors must still be errors.
    async fn recognize_parts(&self, chunk: &AudioChunk) -> Result<ChunkRecognition, BoxError> {
        self.recognize(chunk).await.map(ChunkRecognition::Complete)
    }

    /// Group this many consecutive chunks per recording. None lets the recognizer
    /// schedule independent requests. A final group can be smaller.
    fn fixed_batch_size(&self) -> Option<usize> {
        None
    }

    /// One answer per input in order. Called for grouped requests.
    async fn recognize_batch(&self, chunks: &[&AudioChunk]) -> Vec<Result<Recognition, BoxError>> {
        let mut results = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            results.push(self.recognize(chunk).await);
        }
        results
    }

    /// Whether recognitions carry word timings, as required for gap resends.
    fn word_timings(&self) -> bool {
        true
    }

    /// Longest audio (padding included) accepted per request.
    fn max_audio_duration(&self) -> Option<Duration> {
        None
    }

    /// How many requests may usefully be in flight at once.
    fn max_in_flight(&self) -> usize {
        1
    }
}

/// Whether an answer is eligible for the usual missed-speech resends.
#[derive(Debug, Clone)]
pub enum ChunkRecognition {
    /// A regular answer, including genuine silence.
    Complete(Recognition),
    /// The recognizer already retried unfinished speech. Further missed speech
    /// is reported as gaps without starting a new retry budget.
    Recovered(Vec<RecognitionPart>),
}

/// One part of a recognition request, in absolute source seconds.
/// Word timings are relative to the part's own padded input.
#[derive(Debug, Clone)]
pub struct RecognitionPart {
    /// Start of this part, excluding padding.
    pub start: f64,
    /// End of this part, excluding padding.
    pub end: f64,
    /// Padding before this part's first source sample, in seconds.
    pub lead_in: f64,
    /// A confirmed answer (possibly silence), or `None` for an unresolved interval.
    pub recognition: Option<Recognition>,
}

impl RecognitionPart {
    /// One complete answer covering the original request.
    pub fn complete(chunk: &AudioChunk, recognition: Recognition) -> Self {
        Self {
            start: chunk.start,
            end: chunk.end,
            lead_in: chunk.lead_in,
            recognition: Some(recognition),
        }
    }
}

/// A transcription with all unresolved intervals explicitly accounted for.
#[derive(Debug, Default)]
pub struct Transcription {
    /// Confirmed text in source order.
    pub segments: Vec<Segment>,
    /// Unresolved speech in source order, including failed gap resends.
    pub gaps: Vec<RecognitionGap>,
    /// Detected speech, excluding padding and pauses between speech spans.
    pub speech_duration: Duration,
    /// Detected speech inside unresolved intervals, counted once.
    pub unresolved_duration: Duration,
}

/// Source interval for which recognition did not finish.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecognitionGap {
    /// Index of the parent speech chunk.
    pub index: usize,
    /// Start in seconds in the original recording.
    pub start: f64,
    /// End in seconds in the original recording.
    pub end: f64,
    /// Whether the original chunk succeeded and only its gap resend failed.
    pub resend: bool,
}

/// What a recognizer heard in one chunk: zero or more utterances, in order.
///
/// When every utterance carries word timings, each becomes its own [`Segment`] bounded by its
/// first and last word; otherwise the chunk becomes one segment spanning the chunk.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Recognition {
    /// Utterances in the order they were spoken.
    pub utterances: Vec<Utterance>,
}

impl Recognition {
    /// A single utterance without word timings.
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            utterances: vec![Utterance {
                text: text.into(),
                words: Vec::new(),
            }],
        }
    }
}

/// One stretch of recognized speech.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Utterance {
    /// Recognized text.
    pub text: String,
    /// Word timings relative to the start of the chunk audio (padding included).
    pub words: Vec<Word>,
}

#[async_trait]
impl<T: Transcriber + ?Sized> Transcriber for std::sync::Arc<T> {
    async fn transcribe(
        &self,
        media: &Path,
        progress: &dyn Progress<TranscribeEvent>,
    ) -> Result<Vec<Segment>> {
        (**self).transcribe(media, progress).await
    }
}

#[async_trait]
impl<T: CaptionProvider + ?Sized> CaptionProvider for std::sync::Arc<T> {
    async fn resolve(&self, url: &str, ytdlp: &YtDlp) -> Result<Vec<MediaItem>> {
        (**self).resolve(url, ytdlp).await
    }

    async fn fetch(&self, item: &MediaItem, ytdlp: &YtDlp) -> Result<Vec<Segment>> {
        (**self).fetch(item, ytdlp).await
    }
}

#[async_trait]
impl<T: ChunkRecognizer + ?Sized> ChunkRecognizer for std::sync::Arc<T> {
    async fn recognize(&self, chunk: &AudioChunk) -> Result<Recognition, BoxError> {
        (**self).recognize(chunk).await
    }

    async fn recognize_parts(&self, chunk: &AudioChunk) -> Result<ChunkRecognition, BoxError> {
        (**self).recognize_parts(chunk).await
    }

    fn fixed_batch_size(&self) -> Option<usize> {
        (**self).fixed_batch_size()
    }
    async fn recognize_batch(&self, chunks: &[&AudioChunk]) -> Vec<Result<Recognition, BoxError>> {
        (**self).recognize_batch(chunks).await
    }

    fn word_timings(&self) -> bool {
        (**self).word_timings()
    }

    fn max_audio_duration(&self) -> Option<Duration> {
        (**self).max_audio_duration()
    }

    fn max_in_flight(&self) -> usize {
        (**self).max_in_flight()
    }
}
