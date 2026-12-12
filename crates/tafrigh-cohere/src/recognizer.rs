use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use tafrigh::audio::{AudioChunk, SAMPLE_RATE};
use tafrigh::{BoxError, ChunkRecognizer, Recognition, Utterance, Word};
use tokio::sync::{mpsc, oneshot};
use transcribe_cpp::{
    Backend, DeviceType, Model, ModelOptions, RunOptions, Session, SessionOptions, TimestampKind,
    Transcript,
};

use crate::{CohereConfig, CohereError, DownloadProgress, MAX_THREADS, ModelSource};

/// One sample at 16 kHz, in nanoseconds.
const SAMPLE_NANOS: u64 = 1_000_000_000 / SAMPLE_RATE as u64;
/// The longest supported audio per call, padding included: 30 s plus 0.5 s on each side.
/// Longer input can silently lose text even below transcribe.cpp's encoder capacity.
pub const MAX_AUDIO_DURATION: Duration = Duration::from_secs(31);
/// The fewest samples both models handle: two 160-sample hops (20 ms). Per-feature mel
/// normalization divides by the valid frame count minus one, so V2 rejects shorter audio and V1
/// can divide by zero. A shorter chunk is too short for any speech.
const MIN_SAMPLES: usize = 320;
static BACKENDS: OnceLock<Result<(), String>> = OnceLock::new();

/// A loaded Cohere model. Clones share the same bounded inference queue and native session.
#[derive(Debug, Clone)]
pub struct CohereRecognizer {
    backend: String,
    is_v2: bool,
    device_name: String,
    max_audio_duration: Duration,
    /// `max_audio_duration` in samples, so chunks are checked exactly.
    max_samples: usize,
    batch_size: usize,
    threads: usize,
    word_timings: bool,
    requests: Queue,
}

#[derive(Debug, Clone)]
enum Queue {
    Dynamic(mpsc::Sender<Request>),
    Fixed(mpsc::Sender<Vec<Request>>),
}

impl Queue {
    async fn closed(&self) {
        match self {
            Self::Dynamic(tx) => tx.closed().await,
            Self::Fixed(tx) => tx.closed().await,
        }
    }
}

enum Batches {
    Dynamic {
        receiver: mpsc::Receiver<Request>,
        size: usize,
        wait: Duration,
    },
    Fixed(mpsc::Receiver<Vec<Request>>),
}

impl Batches {
    fn channel(fixed: bool, size: usize, wait: Duration) -> (Queue, Self) {
        if fixed {
            // A single message owns a whole file-local group. One queued group
            // allows the next batch to prepare while the current batch is running.
            let (tx, rx) = mpsc::channel(1);
            (Queue::Fixed(tx), Self::Fixed(rx))
        } else {
            let (tx, receiver) = mpsc::channel(size);
            (
                Queue::Dynamic(tx),
                Self::Dynamic {
                    receiver,
                    size,
                    wait,
                },
            )
        }
    }

    async fn next(&mut self) -> Option<Vec<Request>> {
        match self {
            Self::Dynamic {
                receiver,
                size,
                wait,
            } => {
                let first = receiver.recv().await?;
                Some(collect_batch(receiver, first, *size, *wait).await)
            }
            Self::Fixed(rx) => {
                let mut group = rx.recv().await?;
                group.retain(|request| !request.reply.is_closed());
                Some(group)
            }
        }
    }
}

struct Request {
    pcm: Vec<f32>,
    /// Where the chunk is, for warnings: its index and source start and end in seconds.
    chunk: (usize, f64, f64),
    reply: oneshot::Sender<Result<Recognition, CohereError>>,
}

impl Request {
    fn new(chunk: &AudioChunk, reply: oneshot::Sender<Result<Recognition, CohereError>>) -> Self {
        Self {
            pcm: pcm_f32(chunk),
            chunk: (chunk.index, chunk.start, chunk.end),
            reply,
        }
    }
}

impl CohereRecognizer {
    /// Resolves the model, downloading a variant if needed, and opens a session on a blocking thread.
    ///
    /// Requires a Tokio runtime. `auto` tries a GPU and retries loading on CPU if necessary;
    /// `gpu` and `gpu:N` fail if the requested GPU is unavailable or cannot load the model.
    pub async fn load(config: CohereConfig) -> Result<Self, CohereError> {
        Self::load_with_progress(config, |_| {}).await
    }

    /// Like [`Self::load`], reporting download byte counts to a callback.
    ///
    /// Local files and already cached variants do not invoke the callback.
    pub async fn load_with_progress(
        config: CohereConfig,
        progress: impl Fn(DownloadProgress) + Send + Sync,
    ) -> Result<Self, CohereError> {
        Self::load_inner(config, progress, TimestampKind::None).await
    }

    /// Like [`Self::load_with_progress`], with native word alignment for V2 and V2 Nano.
    /// Pass `|_| {}` to ignore download progress. V1 does not support word timings.
    pub async fn load_with_word_timings(
        config: CohereConfig,
        progress: impl Fn(DownloadProgress) + Send + Sync,
    ) -> Result<Self, CohereError> {
        if matches!(&config.model, ModelSource::Variant(variant) if !variant.is_v2()) {
            return Err(CohereError::Config(
                "word timings require Cohere Transcribe 2.0 or 2.0 Nano".into(),
            ));
        }
        Self::load_inner(config, progress, TimestampKind::Word).await
    }

    async fn load_inner(
        config: CohereConfig,
        progress: impl Fn(DownloadProgress) + Send + Sync,
        timestamps: TimestampKind,
    ) -> Result<Self, CohereError> {
        config.validate()?;
        let path = config
            .model
            .resolve(config.model_dir.as_deref(), &progress)
            .await?;
        if config.fixed_batches {
            let file = path.clone();
            let digest =
                tokio::task::spawn_blocking(move || tafrigh::models::file_sha256(&file)).await??;
            tracing::info!("Cohere fixed batches, model SHA-256 {digest}");
        }
        let settings = config.clone();
        let LoadedSession {
            session,
            threads,
            is_v2,
            supports_words,
            device,
        } = tokio::task::spawn_blocking(move || load_session(&settings, &path)).await??;
        let word_timings = timestamps == TimestampKind::Word;
        if word_timings && !supports_words {
            return Err(CohereError::Config(
                "this Cohere model does not support word timings".into(),
            ));
        }
        let backend = session.model().backend();
        let batch_size = if is_gpu(&device) {
            config.batch_size
        } else {
            1
        };
        let device_name = device.description;
        let limits = session.limits()?;
        let limit_ms = limits.effective_max_audio_ms;
        let max_audio_duration = u64::try_from(limit_ms)
            .ok()
            .filter(|&limit| limit > 0)
            .map_or(MAX_AUDIO_DURATION, |limit| {
                // transcribe.cpp rejects exactly the limit it reports; stay one sample under.
                Duration::from_millis(limit)
                    .saturating_sub(Duration::from_nanos(SAMPLE_NANOS))
                    .min(MAX_AUDIO_DURATION)
            });
        tracing::debug!(
            backend,
            device = %device_name,
            ?limits,
            batch_size,
            threads,
            "opened Cohere session"
        );
        let (requests, batches) =
            Batches::channel(config.fixed_batches, batch_size, config.batch_wait);
        let options = RunOptions {
            language: Some(config.language.code().into()),
            timestamps,
            // Cohere hard-codes the <|pnc|> prompt; it has no PNC toggle.
            ..RunOptions::default()
        };
        tokio::spawn(worker(session, batches, options));
        Ok(Self {
            backend,
            is_v2,
            device_name,
            max_audio_duration,
            max_samples: samples_in(max_audio_duration),
            batch_size,
            threads,
            word_timings,
            requests,
        })
    }

    /// Whether the loaded architecture is Cohere Transcribe 2, including Nano.
    pub fn is_v2(&self) -> bool {
        self.is_v2
    }

    /// Native name of the actual compute backend, such as `CPU`, `CUDA0` or `Metal`.
    pub fn backend(&self) -> &str {
        &self.backend
    }

    /// Description of the device that owns the model weights.
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Actual maximum batch size after device selection: always one on CPU.
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Positive native inference thread count after automatic selection, if requested.
    /// Other process work, including single-chunk mel preprocessing, has its own threads.
    pub fn threads(&self) -> usize {
        self.threads
    }
}

fn is_gpu(device: &transcribe_cpp::Device) -> bool {
    matches!(device.device_type, DeviceType::Gpu | DeviceType::Igpu)
}

struct LoadedSession {
    session: Session,
    threads: usize,
    is_v2: bool,
    supports_words: bool,
    device: transcribe_cpp::Device,
}

fn load_session(config: &CohereConfig, path: &Path) -> Result<LoadedSession, CohereError> {
    // Validate the file before initializing native backends or allocating weights.
    if !std::fs::metadata(path)?.is_file() {
        return Err(CohereError::Config(
            "the model path is not a regular file".into(),
        ));
    }
    // Native and ggml messages go to the `log` crate (target `transcribe_cpp`) instead of
    // stderr, so applications decide what to show.
    transcribe_cpp::init_logging();
    // Backend registration mutates process-global native state and must precede enumeration.
    BACKENDS
        .get_or_init(|| transcribe_cpp::init_backends_default().map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| CohereError::Config(error.clone()))?;
    let gpu = config
        .device
        .pick(transcribe_cpp::devices().into_iter().filter(is_gpu))
        .map_err(|error| CohereError::Config(error.to_string()))?;
    if let Some(gpu) = gpu {
        match open_session(
            config,
            path,
            &ModelOptions {
                backend: Backend::Auto,
                device: Some(gpu),
                ..ModelOptions::default()
            },
        ) {
            Ok(session) => return Ok(session),
            Err(error) if config.device.falls_back() => {
                tracing::warn!(%error, "Cohere GPU loading failed; retrying on CPU");
            }
            Err(error) => return Err(error),
        }
    }
    open_session(
        config,
        path,
        &ModelOptions {
            backend: Backend::Cpu,
            device: None,
            ..ModelOptions::default()
        },
    )
}

fn open_session(
    config: &CohereConfig,
    path: &Path,
    options: &ModelOptions,
) -> Result<LoadedSession, CohereError> {
    let model = Model::load_with(path, options)?;
    let is_v2 = match model.arch().as_str() {
        "cohere_asr" => false,
        "cohere_v2" => true,
        arch => {
            return Err(CohereError::Config(format!(
                "expected a Cohere GGUF model, found architecture {arch:?}"
            )));
        }
    };
    let capabilities = model.capabilities()?;
    if capabilities.native_sample_rate != SAMPLE_RATE as i32 {
        return Err(CohereError::Config(
            "the model must accept 16 kHz PCM".into(),
        ));
    }
    if !capabilities
        .languages
        .iter()
        .any(|language| language == config.language.code())
    {
        return Err(CohereError::Config(format!(
            "the model does not support language {}",
            config.language
        )));
    }
    let supports_words = matches!(
        capabilities.max_timestamp_kind,
        TimestampKind::Word | TimestampKind::Token
    );
    let device = model.device()?;
    let threads = if config.threads == 0 {
        let available = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        automatic_threads(is_gpu(&device), available)
    } else {
        config.threads
    };
    let session = model.session_with(&SessionOptions {
        n_threads: threads as i32,
        ..SessionOptions::default()
    })?;
    Ok(LoadedSession {
        session,
        threads,
        is_v2,
        supports_words,
        device,
    })
}

/// Leave room for decoding and VAD on GPU. On CPU, preserve the native eight-thread ceiling
/// while using Rust's quota-aware available parallelism instead of native affinity alone.
fn automatic_threads(gpu: bool, available: usize) -> usize {
    if gpu {
        available.saturating_sub(2).clamp(1, MAX_THREADS)
    } else {
        available.clamp(1, 8)
    }
}

impl CohereRecognizer {
    async fn recognize_individually(
        &self,
        chunks: &[&AudioChunk],
    ) -> Vec<Result<Recognition, BoxError>> {
        let mut results = Vec::new();
        for chunk in chunks {
            results.push(self.recognize(chunk).await);
        }
        results
    }

    async fn answer(
        &self,
        chunk: &AudioChunk,
        result: oneshot::Receiver<Result<Recognition, CohereError>>,
    ) -> Result<Recognition, BoxError> {
        let answer = tafrigh::models::worker_reply(result, self.requests.closed())
            .await
            .ok_or(CohereError::WorkerStopped)?;
        let mut recognition = answer?;
        if self.word_timings {
            for utterance in &mut recognition.utterances {
                fit_edge_words(&mut utterance.words, chunk);
            }
        }
        Ok(recognition)
    }
}

#[async_trait]
impl ChunkRecognizer for CohereRecognizer {
    fn fixed_batch_size(&self) -> Option<usize> {
        matches!(self.requests, Queue::Fixed(_)).then_some(self.batch_size)
    }

    async fn recognize(&self, chunk: &AudioChunk) -> Result<Recognition, BoxError> {
        if chunk.samples.len() > self.max_samples {
            return Err(Box::new(CohereError::Config(format!(
                "audio including padding exceeds the Cohere limit of {:?}",
                self.max_audio_duration
            ))));
        }
        // The model rejects such short audio, which can't hold speech anyway. Treating it as
        // silence keeps a short last chunk, such as the end of fixed windows without padding,
        // from failing the whole recording.
        if chunk.samples.len() < MIN_SAMPLES {
            return Ok(Recognition::default());
        }
        let (reply, result) = oneshot::channel();
        match &self.requests {
            Queue::Dynamic(sender) => {
                let permit = sender
                    .reserve()
                    .await
                    .map_err(|_| CohereError::WorkerStopped)?;
                permit.send(Request::new(chunk, reply));
            }
            Queue::Fixed(sender) => {
                let permit = sender
                    .reserve()
                    .await
                    .map_err(|_| CohereError::WorkerStopped)?;
                permit.send(vec![Request::new(chunk, reply)]);
            }
        }
        self.answer(chunk, result).await
    }

    async fn recognize_batch(&self, chunks: &[&AudioChunk]) -> Vec<Result<Recognition, BoxError>> {
        let Queue::Fixed(sender) = &self.requests else {
            return self.recognize_individually(chunks).await;
        };
        if chunks.len() > self.batch_size
            || chunks.iter().any(|c| c.samples.len() > self.max_samples)
        {
            return self.recognize_individually(chunks).await;
        }
        let count = chunks
            .iter()
            .filter(|c| c.samples.len() >= MIN_SAMPLES)
            .count();
        if count == 0 {
            return chunks.iter().map(|_| Ok(Recognition::default())).collect();
        }
        // Reserve space before allocating float PCM, even for partial groups.
        let Ok(permit) = sender.reserve().await else {
            return chunks
                .iter()
                .map(|_| Err(CohereError::WorkerStopped.into()))
                .collect();
        };
        let mut pending = Vec::with_capacity(chunks.len());
        let mut group = Vec::with_capacity(count);
        for chunk in chunks {
            if chunk.samples.len() < MIN_SAMPLES {
                pending.push(None);
                continue;
            }
            let (reply, result) = oneshot::channel();
            group.push(Request::new(chunk, reply));
            pending.push(Some(result));
        }
        permit.send(group);
        let mut results = Vec::with_capacity(chunks.len());
        for (chunk, response) in chunks.iter().zip(pending) {
            results.push(match response {
                Some(rx) => self.answer(chunk, rx).await,
                None => Ok(Recognition::default()),
            });
        }
        results
    }

    fn word_timings(&self) -> bool {
        self.word_timings
    }

    fn max_audio_duration(&self) -> Option<Duration> {
        Some(self.max_audio_duration)
    }

    fn max_in_flight(&self) -> usize {
        // Keep one batch ready while the session works on the current one.
        // Reserving before conversion bounds request float PCM to two batches across all files.
        // Each file also retains its in-flight i16 chunks and the core's producer queue.
        2 * self.batch_size
    }
}

/// Whole samples in `duration`.
fn samples_in(duration: Duration) -> usize {
    usize::try_from(duration.as_nanos() / u128::from(SAMPLE_NANOS)).unwrap_or(usize::MAX)
}

/// The aligner can place a word entirely in the padding. Clamping both ends to the
/// speech boundary would make that subtitle disappear. Reserve one alignment frame
/// (10 ms) per word at a crowded edge, keeping the other boundaries in place.
fn fit_edge_words(words: &mut [Word], chunk: &AudioChunk) {
    let start = chunk.lead_in;
    let duration = chunk.end - chunk.start;
    let end = start + duration;
    let (Some(first), Some(last)) = (words.first(), words.last()) else {
        return;
    };
    // The subtitle writers round to milliseconds.
    if duration <= 0.0 || (first.end - start >= 0.001 && end - last.start >= 0.001) {
        return;
    }
    Word::fit(words, start, end);
}

fn pcm_f32(chunk: &AudioChunk) -> Vec<f32> {
    #[cfg(test)]
    tests::converting_pcm();
    chunk.pcm_f32()
}

/// What one utterance of a batch produced. When the model repeats itself or runs out of
/// tokens, the chunk keeps the text produced until then (transcribe.cpp drops the repeats),
/// with a warning, rather than failing; other errors fail the chunk.
fn outcome(
    result: Result<Transcript, transcribe_cpp::Error>,
    (index, start, end): (usize, f64, f64),
) -> Result<Recognition, CohereError> {
    let (partial, problem) = match result {
        Ok(transcript) => return Ok(recognition(transcript)),
        Err(transcribe_cpp::Error::OutputRepetition {
            partial: Some(partial),
            ..
        }) => (
            partial,
            "the model started repeating itself; kept the text before the repeats",
        ),
        Err(transcribe_cpp::Error::OutputTruncated {
            partial: Some(partial),
            ..
        }) => (
            partial,
            "the model reached its token limit; kept the text up to it",
        ),
        Err(error) => return Err(CohereError::Inference(Arc::new(error))),
    };
    tracing::warn!("chunk #{index} ({start:.2}s–{end:.2}s): {problem}");
    Ok(recognition(*partial))
}

fn recognition(transcript: Transcript) -> Recognition {
    let text = transcript.text.trim();
    if text.is_empty() {
        return Recognition::default();
    }
    // Keep times relative to the padded audio. The chunked transcriber maps them to the file.
    let mut words: Vec<Word> = transcript
        .words
        .into_iter()
        .filter(|word| word.t0_ms >= 0 && word.t1_ms >= word.t0_ms && !word.text.trim().is_empty())
        .map(|word| Word {
            start: word.t0_ms as f64 / 1000.0,
            end: word.t1_ms as f64 / 1000.0,
            text: word.text,
            confidence: None,
        })
        .collect();
    preserve_display_text(text, &mut words);
    Recognition {
        utterances: vec![Utterance {
            text: text.into(),
            words,
        }],
    }
}

// CTC may omit standalone marks or the decoder's replacement character.
// Only restore display text when the entire sequence agrees with the alignment.
fn preserve_display_text(text: &str, words: &mut [Word]) {
    if words.is_empty()
        || (!text.contains(char::REPLACEMENT_CHARACTER)
            && text.split_whitespace().count() <= words.len())
    {
        return;
    }
    let mut extras = Vec::new();
    let mut replacements = Vec::new();
    let mut next = 0;
    for token in text.split_whitespace() {
        if let Some(word) = words.get(next) {
            if token == word.text {
                next += 1;
                continue;
            }
            if token
                .chars()
                .filter(|&ch| ch != char::REPLACEMENT_CHARACTER)
                .eq(word.text.chars())
            {
                replacements.push((next, token));
                next += 1;
                continue;
            }
        }
        if !token.chars().all(|ch| {
            matches!(
                ch,
                '\u{064b}'..='\u{0652}' | '\u{0670}' | char::REPLACEMENT_CHARACTER
            )
        }) {
            return;
        }
        extras.push((next, token));
    }
    if next != words.len() {
        return;
    }
    for (index, token) in replacements {
        token.clone_into(&mut words[index].text);
    }
    let mut prefix = String::new();
    for (index, mark) in extras {
        if index == 0 {
            prefix.push_str(mark);
            prefix.push(' ');
        } else {
            words[index - 1].text.push(' ');
            words[index - 1].text.push_str(mark);
        }
    }
    words[0].text.insert_str(0, &prefix);
}

async fn collect_batch(
    receiver: &mut mpsc::Receiver<Request>,
    first: Request,
    size: usize,
    wait: Duration,
) -> Vec<Request> {
    let mut requests = vec![first];
    let deadline = tokio::time::Instant::now() + wait;
    while requests.len() < size {
        match receiver.try_recv() {
            Ok(request) => requests.push(request),
            Err(mpsc::error::TryRecvError::Disconnected) => break,
            Err(mpsc::error::TryRecvError::Empty) => {
                match tokio::time::timeout_at(deadline, receiver.recv()).await {
                    Ok(Some(request)) => requests.push(request),
                    _ => break,
                }
            }
        }
    }
    requests.retain(|request| !request.reply.is_closed());
    requests
}

async fn worker(mut session: Session, mut batches: Batches, options: RunOptions) {
    while let Some(requests) = batches.next().await {
        if requests.is_empty() {
            continue;
        }
        let options = options.clone();
        let task = tokio::task::spawn_blocking(move || {
            tracing::debug!(batch_size = requests.len(), "recognizing Cohere batch");
            let pcm: Vec<&[f32]> = requests
                .iter()
                .map(|request| request.pcm.as_slice())
                .collect();
            match session.run_batch(&pcm, &options) {
                Ok(results) if results.len() == requests.len() => {
                    for (request, result) in requests.into_iter().zip(results) {
                        let _ = request.reply.send(outcome(result, request.chunk));
                    }
                }
                Ok(_) => {
                    for request in requests {
                        let _ = request.reply.send(Err(CohereError::WorkerStopped));
                    }
                }
                Err(error) => {
                    let error = Arc::new(error);
                    for request in requests {
                        let _ = request
                            .reply
                            .send(Err(CohereError::Inference(error.clone())));
                    }
                }
            }
            session
        });
        match task.await {
            Ok(returned) => session = returned,
            Err(error) => {
                tracing::error!(%error, "Cohere inference worker failed");
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use tafrigh::segment::FixedWindows;
    use tafrigh::{ChunkOptions, ChunkedTranscriber, NoProgress, Transcriber};

    use super::*;

    thread_local! {
        static PCM_CONVERSIONS: Cell<usize> = const { Cell::new(0) };
        static ON_PCM_CONVERSION: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    }

    pub(super) fn converting_pcm() {
        PCM_CONVERSIONS.set(PCM_CONVERSIONS.get() + 1);
        let hook = ON_PCM_CONVERSION.with_borrow_mut(Option::take);
        if let Some(hook) = hook {
            hook();
        }
    }

    /// A recognizer whose requests arrive on the returned receiver instead of a model.
    fn fake_recognizer() -> (CohereRecognizer, mpsc::Receiver<Request>) {
        let (requests, receiver) = mpsc::channel(8);
        let recognizer = CohereRecognizer {
            backend: "fake".into(),
            is_v2: false,
            device_name: "fake".into(),
            max_audio_duration: MAX_AUDIO_DURATION,
            max_samples: samples_in(MAX_AUDIO_DURATION),
            batch_size: 1,
            threads: 1,
            word_timings: false,
            requests: Queue::Dynamic(requests),
        };
        (recognizer, receiver)
    }

    fn chunk(samples: Vec<i16>) -> AudioChunk {
        AudioChunk {
            index: 0,
            start: 0.0,
            end: 0.0,
            lead_in: 0.0,
            samples,
        }
    }

    #[test]
    fn automatic_threads_respect_available_cpus_and_native_limits() {
        for (available, cpu, gpu) in [
            (1, 1, 1),
            (2, 2, 1),
            (6, 6, 4),
            (28, 8, 26),
            (512, 8, 510),
            (515, 8, 512),
            (1024, 8, 512),
        ] {
            assert_eq!(automatic_threads(false, available), cpu);
            assert_eq!(automatic_threads(true, available), gpu);
        }
    }

    #[tokio::test]
    async fn accepts_exactly_31_seconds_but_rejects_one_more_sample_before_queueing() {
        let (recognizer, mut receiver) = fake_recognizer();
        assert_eq!(
            recognizer.max_audio_duration(),
            Some(Duration::from_secs(31))
        );
        let samples = 31 * SAMPLE_RATE as usize;
        let boundary = chunk(vec![0; samples]);
        let worker = tokio::spawn(async move {
            let request = receiver.recv().await.unwrap();
            assert_eq!(request.pcm.len(), samples);
            request.reply.send(Ok(Recognition::text("نص"))).unwrap();
        });
        assert_eq!(
            recognizer.recognize(&boundary).await.unwrap(),
            Recognition::text("نص")
        );
        worker.await.unwrap();

        // The closed queue would return WorkerStopped if this reached inference.
        let error = recognizer
            .recognize(&chunk(vec![0; samples + 1]))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("Cohere limit of 31s"), "{error}");
    }

    #[test]
    fn chunking_accepts_30_seconds_with_default_padding_and_rejects_more() {
        let (recognizer, _receiver) = fake_recognizer();
        let window = Duration::from_secs(30);
        let mut options = tafrigh::ChunkOptions {
            max_chunk: window,
            ..tafrigh::ChunkOptions::default()
        };
        assert!(
            tafrigh::ChunkedTranscriber::new(
                FixedWindows::new(window).unwrap(),
                recognizer.clone(),
                options.clone(),
            )
            .is_ok()
        );
        options.max_chunk += Duration::from_nanos(SAMPLE_NANOS);
        let error = tafrigh::ChunkedTranscriber::new(
            FixedWindows::new(window).unwrap(),
            recognizer,
            options,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("recognizer's 31s limit"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn audio_too_short_for_the_model_is_silence_and_too_long_audio_fails() {
        let (recognizer, receiver) = fake_recognizer();
        // Any request that reaches the worker now fails.
        drop(receiver);
        let short = recognizer.recognize(&chunk(vec![1; MIN_SAMPLES - 1])).await;
        assert_eq!(short.unwrap(), Recognition::default());
        assert!(
            recognizer
                .recognize(&chunk(vec![1; MIN_SAMPLES]))
                .await
                .is_err()
        );
        let long = recognizer
            .recognize(&chunk(vec![0; samples_in(MAX_AUDIO_DURATION) + 1]))
            .await
            .unwrap_err();
        assert!(
            long.to_string().contains("exceeds the Cohere limit"),
            "{long}"
        );
    }

    #[tokio::test]
    async fn a_tiny_last_window_does_not_fail_the_recording() {
        let (recognizer, mut receiver) = fake_recognizer();
        // Answers like transcribe.cpp, which rejects audio shorter than MIN_SAMPLES.
        let worker = tokio::spawn(async move {
            let mut lengths = Vec::new();
            while let Some(request) = receiver.recv().await {
                lengths.push(request.pcm.len());
                let reply = if request.pcm.len() < MIN_SAMPLES {
                    Err(CohereError::Config("too short".into()))
                } else {
                    Ok(Recognition::text("نص"))
                };
                let _ = request.reply.send(reply);
            }
            lengths
        });
        // 30.005 s without padding: one full 30 s window and an 80-sample tail.
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("audio.wav");
        std::fs::write(&path, chunk(vec![0; 480_080]).wav_bytes()).unwrap();
        let options = ChunkOptions {
            max_chunk: Duration::from_secs(30),
            merge: true,
            padding: None,
            ..ChunkOptions::default()
        };
        let windows = FixedWindows::new(Duration::from_secs(30)).unwrap();
        let transcriber = ChunkedTranscriber::new(windows, recognizer, options).unwrap();
        let segments = transcriber.transcribe(&path, &NoProgress).await.unwrap();
        assert_eq!(segments.len(), 1);
        drop(transcriber);
        let lengths = tokio::time::timeout(Duration::from_secs(10), worker).await;
        assert_eq!(lengths.unwrap().unwrap(), [480_000]);
    }

    #[tokio::test]
    async fn comparison_batches_end_at_file_boundaries_even_with_zero_wait() {
        for (cap, batch) in [(None, 3), (Some(2), 2), (Some(1), 1)] {
            let groups = comparison_groups(cap).await;
            let mut expected = Vec::new();
            for positive in [false, true] {
                let chunks = (0..5).map(|i| (positive, i)).collect::<Vec<_>>();
                expected.extend(chunks.chunks(batch).map(<[_]>::to_vec));
            }
            assert_eq!(groups, expected, "in-flight limit {cap:?}");
        }
    }

    async fn comparison_groups(max_in_flight: Option<usize>) -> Vec<Vec<(bool, usize)>> {
        let (mut recognizer, _) = fake_recognizer();
        recognizer.batch_size = 3;
        let (queue, mut batches) = Batches::channel(true, 3, Duration::ZERO);
        recognizer.requests = queue;
        let worker = tokio::spawn(async move {
            let mut groups = Vec::new();
            while let Some(requests) = batches.next().await {
                groups.push(
                    requests
                        .iter()
                        .map(|r| (r.pcm[0] > 0., r.chunk.0))
                        .collect::<Vec<_>>(),
                );
                for req in requests {
                    req.reply.send(Ok(Recognition::text("ok"))).unwrap();
                }
            }
            groups
        });
        let dir = tempfile::tempdir().unwrap();
        let paths = [dir.path().join("p.wav"), dir.path().join("n.wav")];
        for (path, value) in paths.iter().zip([1, -1]) {
            std::fs::write(
                path,
                chunk(vec![value; 5 * SAMPLE_RATE as usize]).wav_bytes(),
            )
            .unwrap();
        }
        let window = Duration::from_secs(1);
        let engine = ChunkedTranscriber::new(
            FixedWindows::new(window).unwrap(),
            recognizer,
            ChunkOptions {
                max_chunk: window,
                max_in_flight,
                padding: None,
                ..Default::default()
            },
        )
        .unwrap();
        let (a, b) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(
                engine.transcribe(&paths[0], &NoProgress),
                engine.transcribe(&paths[1], &NoProgress)
            )
        })
        .await
        .unwrap();
        assert_eq!((a.unwrap().len(), b.unwrap().len()), (5, 5));
        drop(engine);
        let mut groups = worker.await.unwrap();
        groups.sort();
        groups
    }

    #[tokio::test]
    async fn prepares_the_next_batch_before_the_current_batch_finishes() {
        let (mut recognizer, _) = fake_recognizer();
        recognizer.batch_size = 4;
        let (sender, mut receiver) = mpsc::channel(4);
        recognizer.requests = Queue::Dynamic(sender);
        let worker = tokio::spawn(async move {
            let mut requests = Vec::new();
            // Hold the first four answers until the next four requests arrive.
            // With only one batch in flight, this can never finish.
            for _ in 0..8 {
                requests.push(receiver.recv().await.unwrap());
            }
            for request in requests.into_iter().rev() {
                request
                    .reply
                    .send(Ok(Recognition::text(format!("chunk {}", request.chunk.0))))
                    .unwrap();
            }
        });
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("audio.wav");
        std::fs::write(&path, chunk(vec![0; 8 * SAMPLE_RATE as usize]).wav_bytes()).unwrap();
        let options = ChunkOptions {
            max_chunk: Duration::from_secs(1),
            merge: false,
            padding: None,
            ..ChunkOptions::default()
        };
        let windows = FixedWindows::new(Duration::from_secs(1)).unwrap();
        let transcriber = ChunkedTranscriber::new(windows, recognizer, options).unwrap();
        let segments = tokio::time::timeout(
            Duration::from_secs(10),
            transcriber.transcribe(&path, &NoProgress),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>(),
            (0..8).map(|i| format!("chunk {i}")).collect::<Vec<_>>()
        );
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn cancelling_a_request_waiting_for_capacity_does_not_block_the_queue() {
        let (mut recognizer, _) = fake_recognizer();
        let (sender, mut receiver) = mpsc::channel(1);
        recognizer.requests = Queue::Dynamic(sender);
        let audio = chunk(vec![1; MIN_SAMPLES]);
        let mut first = Box::pin(recognizer.recognize(&audio));
        assert!(
            std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
                first.as_mut(),
                cx
            )))
            .await
            .is_pending()
        );
        let mut waiting = Box::pin(recognizer.recognize(&audio));
        assert!(
            std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
                waiting.as_mut(),
                cx
            )))
            .await
            .is_pending()
        );
        drop(waiting);
        let request = receiver.recv().await.unwrap();
        request.reply.send(Ok(Recognition::text("first"))).unwrap();
        assert_eq!(first.await.unwrap(), Recognition::text("first"));
        let mut next = Box::pin(recognizer.recognize(&audio));
        assert!(
            std::future::poll_fn(|cx| std::task::Poll::Ready(std::future::Future::poll(
                next.as_mut(),
                cx
            )))
            .await
            .is_pending()
        );
        let request = receiver
            .try_recv()
            .expect("cancelled waiter must release capacity");
        request.reply.send(Ok(Recognition::text("next"))).unwrap();
        assert_eq!(next.await.unwrap(), Recognition::text("next"));
    }

    #[tokio::test]
    async fn callers_wait_for_queue_capacity_before_converting_pcm() {
        PCM_CONVERSIONS.set(0);
        let (mut recognizer, _) = fake_recognizer();
        let (sender, _receiver) = mpsc::channel(1);
        recognizer.requests = Queue::Dynamic(sender);
        let audio = chunk(vec![1; MIN_SAMPLES]);
        let mut queued = Box::pin(recognizer.recognize(&audio));
        let mut waiting = Box::pin(recognizer.recognize(&audio));
        for future in [&mut queued, &mut waiting] {
            let poll = std::future::poll_fn(|cx| {
                std::task::Poll::Ready(std::future::Future::poll(future.as_mut(), cx))
            })
            .await;
            assert!(poll.is_pending());
        }
        assert_eq!(PCM_CONVERSIONS.get(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn worker_stopping_during_pcm_conversion_does_not_hang() {
        let (recognizer, receiver) = fake_recognizer();
        ON_PCM_CONVERSION.set(Some(Box::new(move || drop(receiver))));
        let audio = chunk(vec![1; MIN_SAMPLES]);
        let error = tokio::time::timeout(Duration::from_secs(1), recognizer.recognize(&audio))
            .await
            .expect("a stopped worker must not leave its caller waiting")
            .unwrap_err();
        assert!(matches!(
            error.downcast_ref::<CohereError>(),
            Some(CohereError::WorkerStopped)
        ));
        assert!(matches!(recognizer.requests, Queue::Dynamic(sender) if sender.is_closed()));
    }

    #[tokio::test]
    async fn completed_reply_is_preserved_when_the_worker_exits() {
        // Covers replies through the first select arm. Preserving a reply delivered between
        // branch polls is a cross-thread race this current-thread test cannot schedule.
        for success in [true, false] {
            let (recognizer, mut receiver) = fake_recognizer();
            let worker = tokio::spawn(async move {
                let request = receiver.recv().await.unwrap();
                let answer = if success {
                    Ok(Recognition::text("completed"))
                } else {
                    Err(CohereError::Config("inference failed".into()))
                };
                request.reply.send(answer).unwrap();
                drop(receiver);
            });
            let answer = recognizer.recognize(&chunk(vec![1; MIN_SAMPLES])).await;
            if success {
                assert_eq!(answer.unwrap(), Recognition::text("completed"));
            } else {
                assert!(matches!(
                    answer.unwrap_err().downcast_ref::<CohereError>(),
                    Some(CohereError::Config(message)) if message == "inference failed"
                ));
            }
            worker.await.unwrap();
        }
    }

    #[tokio::test]
    async fn overlapping_files_keep_their_own_ordered_results() {
        let (mut recognizer, mut receiver) = fake_recognizer();
        recognizer.batch_size = 2;
        let worker = tokio::spawn(async move {
            let mut requests = Vec::new();
            for _ in 0..8 {
                requests.push(receiver.recv().await.unwrap());
            }
            for request in requests.into_iter().rev() {
                let label = if request.pcm[0] > 0.0 {
                    "positive"
                } else {
                    "negative"
                };
                request
                    .reply
                    .send(Ok(Recognition::text(format!(
                        "{label} {}",
                        request.chunk.0
                    ))))
                    .unwrap();
            }
        });
        let directory = tempfile::tempdir().unwrap();
        let positive = directory.path().join("positive.wav");
        let negative = directory.path().join("negative.wav");
        std::fs::write(
            &positive,
            chunk(vec![1; 4 * SAMPLE_RATE as usize]).wav_bytes(),
        )
        .unwrap();
        std::fs::write(
            &negative,
            chunk(vec![-1; 4 * SAMPLE_RATE as usize]).wav_bytes(),
        )
        .unwrap();
        let options = ChunkOptions {
            max_chunk: Duration::from_secs(1),
            merge: false,
            padding: None,
            ..ChunkOptions::default()
        };
        let transcriber = ChunkedTranscriber::new(
            FixedWindows::new(Duration::from_secs(1)).unwrap(),
            recognizer,
            options,
        )
        .unwrap();
        let results = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(
                transcriber.transcribe(&positive, &NoProgress),
                transcriber.transcribe(&negative, &NoProgress)
            )
        })
        .await
        .unwrap();
        for (result, label) in [(results.0, "positive"), (results.1, "negative")] {
            assert_eq!(
                result
                    .unwrap()
                    .iter()
                    .map(|segment| segment.text.clone())
                    .collect::<Vec<_>>(),
                (0..4).map(|i| format!("{label} {i}")).collect::<Vec<_>>()
            );
        }
        worker.await.unwrap();
    }

    #[tokio::test]
    async fn v1_word_timings_fail_before_download() {
        let error = CohereRecognizer::load_with_word_timings(CohereConfig::default(), |_| {
            panic!("should not download V1");
        })
        .await
        .unwrap_err();
        assert!(matches!(error, CohereError::Config(message) if message.contains("word timings")));
    }

    #[test]
    fn empty_text_has_no_utterance_and_unaligned_text_has_no_words() {
        let plain = |text: &str| Transcript {
            text: text.into(),
            ..Default::default()
        };
        assert_eq!(recognition(plain(" \n ")).utterances, []);
        let result = recognition(plain(" مرحبا بالعالم. "));
        assert_eq!(result.utterances.len(), 1);
        assert_eq!(result.utterances[0].text, "مرحبا بالعالم.");
        assert_eq!(result.utterances[0].words, []);
    }

    #[test]
    fn padded_edge_words_keep_a_nonempty_cue_after_removing_padding() {
        let chunk = AudioChunk {
            index: 3,
            start: 20.0,
            end: 22.0,
            lead_in: 0.5,
            samples: vec![],
        };
        let word = |start, end| Word {
            start,
            end,
            text: "كلمة".into(),
            confidence: None,
        };
        let mut words = [
            word(0.32, 0.47),
            word(0.48, 0.77),
            word(1.1, 1.3),
            word(2.2, 2.6),
            word(2.6, 2.8),
        ];
        fit_edge_words(&mut words, &chunk);
        assert_eq!(words[0].start, 0.5);
        assert_eq!(words[1].end, 0.77);
        assert_eq!(words[2], word(1.1, 1.3));
        assert_eq!(words[3].start, 2.2);
        assert_eq!(words[4].end, 2.5);
        assert!(words.iter().all(|w| w.start < w.end));
        assert!(words.windows(2).all(|pair| pair[0].end <= pair[1].start));
    }

    #[test]
    fn replacement_character_survives_only_on_an_otherwise_matching_alignment() {
        let aligned = |text: &str| {
            recognition(Transcript {
                text: text.into(),
                words: ["يرْجِنْ", "الْفِرْجِنْ"]
                    .into_iter()
                    .enumerate()
                    .map(|(i, word)| transcribe_cpp::Word {
                        text: word.into(),
                        t0_ms: i as i64 * 100,
                        t1_ms: i as i64 * 100 + 90,
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            })
        };
        let result = aligned("�يرْجِنْ الْفِرْجِنْ");
        let words = &result.utterances[0].words;
        assert_eq!(words[0].text, "�يرْجِنْ");
        assert_eq!(words[0].end, 0.09);
        let mismatch = aligned("�يرْجِنْ شيء");
        assert_eq!(mismatch.utterances[0].words[0].text, "يرْجِنْ");
    }

    #[test]
    fn standalone_marks_keep_text_without_inventing_times() {
        let original = "كَتَا كَرْ َ الْ َا";
        let transcript = Transcript {
            text: original.into(),
            words: ["كَتَا", "كَرْ", "الْ", "َا"]
                .into_iter()
                .enumerate()
                .map(|(i, word)| transcribe_cpp::Word {
                    text: word.into(),
                    t0_ms: i as i64 * 100,
                    t1_ms: i as i64 * 100 + 90,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        };
        let result = recognition(transcript);
        let u = &result.utterances[0];
        assert_eq!(u.words.len(), 4);
        assert_eq!(
            u.words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            original
        );
        assert_eq!(u.words[1].end, 0.19);
    }

    #[test]
    fn complete_and_partial_results_keep_chunk_relative_word_timings() {
        let word = |text: &str, t0_ms, t1_ms| transcribe_cpp::Word {
            text: text.into(),
            t0_ms,
            t1_ms,
            ..Default::default()
        };
        let transcript = Transcript {
            text: " قال الشيخ. ".into(),
            words: vec![
                word("", 0, 50),
                word("قال", 125, 500),
                word("الشيخ.", 540, 930),
                word("invalid", -1, -1),
                word("invalid", 970, 940),
            ],
            ..Default::default()
        };
        let repeated = transcribe_cpp::Error::OutputRepetition {
            message: "loop".into(),
            partial: Some(Box::new(transcript.clone())),
        };
        let truncated = transcribe_cpp::Error::OutputTruncated {
            message: "budget".into(),
            partial: Some(Box::new(transcript.clone())),
        };
        for result in [Ok(transcript), Err(repeated), Err(truncated)] {
            let recognition = outcome(result, (7, 20.0, 21.0)).unwrap();
            let [utterance] = recognition.utterances.as_slice() else {
                panic!("expected one utterance");
            };
            assert_eq!(utterance.text, "قال الشيخ.");
            assert_eq!(
                utterance.words,
                [
                    Word {
                        text: "قال".into(),
                        start: 0.125,
                        end: 0.5,
                        confidence: None
                    },
                    Word {
                        text: "الشيخ.".into(),
                        start: 0.54,
                        end: 0.93,
                        confidence: None
                    },
                ]
            );
        }
    }

    #[test]
    fn repetition_and_token_limit_stops_keep_the_text_before_them() {
        let partial = |text: &str| {
            Some(Box::new(transcribe_cpp::Transcript {
                text: text.into(),
                ..Default::default()
            }))
        };
        let repeated = transcribe_cpp::Error::OutputRepetition {
            message: "loop".into(),
            partial: partial("قال الشيخ"),
        };
        assert_eq!(
            outcome(Err(repeated), (3, 1.0, 2.0)).unwrap(),
            Recognition::text("قال الشيخ")
        );
        let truncated = transcribe_cpp::Error::OutputTruncated {
            message: "budget".into(),
            partial: partial("نص طويل"),
        };
        assert_eq!(
            outcome(Err(truncated), (0, 0.0, 1.0)).unwrap(),
            Recognition::text("نص طويل")
        );
        let other = transcribe_cpp::Error::InputTooLong("too long".into());
        assert!(outcome(Err(other), (0, 0.0, 1.0)).is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn partial_batches_flush_and_cancelled_requests_are_dropped() {
        let (sender, mut receiver) = mpsc::channel(4);
        let (reply, result) = oneshot::channel();
        let first = Request {
            pcm: vec![0.0],
            chunk: (0, 0.0, 0.0),
            reply,
        };
        let (cancelled, cancelled_result) = oneshot::channel();
        drop(cancelled_result);
        sender
            .send(Request {
                pcm: vec![1.0],
                chunk: (1, 0.0, 0.0),
                reply: cancelled,
            })
            .await
            .unwrap();
        let requests = collect_batch(&mut receiver, first, 4, Duration::from_millis(10)).await;
        assert_eq!(requests.len(), 1);
        requests
            .into_iter()
            .next()
            .unwrap()
            .reply
            .send(Ok(Recognition::text("done")))
            .unwrap();
        assert_eq!(result.await.unwrap().unwrap(), Recognition::text("done"));
    }

    #[tokio::test]
    async fn full_batches_leave_extra_requests_queued() {
        let (sender, mut receiver) = mpsc::channel(3);
        let mut results = Vec::new();
        for _ in 0..3 {
            let (reply, result) = oneshot::channel();
            results.push(result);
            sender
                .send(Request {
                    pcm: vec![0.0],
                    chunk: (0, 0.0, 0.0),
                    reply,
                })
                .await
                .unwrap();
        }
        let first = receiver.recv().await.unwrap();
        let requests = collect_batch(&mut receiver, first, 2, Duration::from_secs(1)).await;
        assert_eq!(requests.len(), 2);
        assert!(receiver.try_recv().is_ok());
    }
}
