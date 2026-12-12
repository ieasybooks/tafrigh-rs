//! Turns parsed arguments into a plan of library settings, and checks the external programs
//! a run uses.
//!
//! Each option's own range is checked here, while parsing, so those mistakes fail with Usage's
//! diagnostics and exit code before any program, model or network request is touched. Library
//! constructors still check how settings fit together when the run starts, such as whether
//! `--max-chunk` leaves room for the detector's speech padding.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::bail;
use tafrigh::audio::{Decoder, Padding};
use tafrigh::output::{BuiltinFormat, OutputMode, OutputWriter};
use tafrigh::segment::firered::{FireRedConfig, FireRedSegmenter};
use tafrigh::segment::silero::{SileroConfig, SileroSegmenter};
use tafrigh::segment::{FixedWindows, Segmenter};
use tafrigh::source::{Input, YtDlp};
use tafrigh::{ChunkOptions, ChunkRecognizer, ChunkedTranscriber};
#[cfg(feature = "cohere")]
use tafrigh_cohere::{CohereConfig, Language, MAX_BATCH_SIZE, ModelSource, ModelVariant};
use tafrigh_wit::{AudioFormat, Endpoint, WitConfig};
use tafrigh_youtube::YoutubeCaptions;
use usage_rs::{Event, Parser, ValidationError};

use crate::cli::{self, Args, Cli, Command, Completions, FormatChoice, Output, Tools, Transcriber};

/// What the command line asks for, with each option checked.
pub enum Plan {
    /// Transcribe or retrieve captions.
    Transcribe(Box<Run>),
    /// Generate or install shell completions.
    Completions(Completions),
    /// Print the Usage specification.
    Spec,
}

/// A transcription run built from checked options.
pub struct Run {
    pub inputs: Vec<Input>,
    pub backend: Backend,
    pub output: OutputWriter,
    pub output_mode: OutputMode,
    pub ytdlp: YtDlp,
    pub recursive: bool,
    pub skip_existing: bool,
    pub sample: usize,
    pub quiet: bool,
    pub verbose: u8,
}

/// The backend a run uses, with its settings.
pub enum Backend {
    /// Recognize the audio of each input, chunk by chunk.
    Audio(Box<AudioRun>),
    /// Retrieve existing YouTube captions.
    Youtube(YoutubeCaptions),
}

/// How an audio backend decodes, segments and chunks recordings, and what recognizes them.
pub struct AudioRun {
    pub audio: Audio,
    pub recognizer: Recognizer,
}

/// How audio backends decode, segment and chunk recordings.
pub struct Audio {
    pub decoder: Decoder,
    vad: cli::Vad,
    threshold: f32,
    min_speech: Duration,
    min_silence: Duration,
    speech_pad: Duration,
    pub chunks: ChunkOptions,
    #[cfg(feature = "cohere")]
    default_window: bool,
}

/// The recognizer of an audio backend, with its settings.
pub enum Recognizer {
    Wit(WitConfig),
    #[cfg(feature = "cohere")]
    Cohere {
        config: CohereConfig,
        word_timings: bool,
    },
    #[cfg(feature = "audar")]
    Audar(tafrigh_audar::AudarConfig),
    #[cfg(feature = "tinyasr")]
    Tinyasr(tafrigh_tinyasr::TinyAsrConfig),
}

/// The segmenter `--vad` selects, configured. Built when the run starts, because loading
/// the speech models takes a moment.
enum SegmenterConfig {
    Silero(SileroConfig),
    FireRed(FireRedConfig),
    FixedWindows(Duration),
}

impl SegmenterConfig {
    fn build(self) -> tafrigh::Result<Arc<dyn Segmenter>> {
        Ok(match self {
            Self::Silero(config) => Arc::new(SileroSegmenter::new(config)?),
            Self::FireRed(config) => Arc::new(FireRedSegmenter::new(config)?),
            Self::FixedWindows(window) => Arc::new(FixedWindows::new(window)?),
        })
    }
}

impl Plan {
    /// Parse options and reject explicit flags the selected backend does not use.
    pub fn parse_from<'v>(argv: &[&'v OsStr]) -> Result<Self, usage_rs::Error<'static, 'v>> {
        let cli = Cli::parse_from(argv)?;
        let typed = typed_options(argv)?;
        Self::new(cli, &typed).map_err(ValidationError::into_parse_error)
    }

    fn new(cli: Cli, typed: &Typed) -> Result<Self, ValidationError> {
        Ok(match cli.command {
            Command::Transcribe(args) => Self::Transcribe(Box::new(Run::new(&args, typed)?)),
            Command::Completions(args) => Self::Completions(args),
            Command::Spec => Self::Spec,
        })
    }
}

/// Long names of the options typed on the command line, such as `merge` for `--no-merge`.
type Typed = HashSet<&'static str>;

/// Usage's binding events contain only argv flags, including negations and short forms.
/// Environment fallbacks and declared defaults never produce these events. Argument files
/// have already been expanded by `command::parse`.
fn typed_options<'v>(argv: &[&'v OsStr]) -> Result<Typed, usage_rs::Error<'static, 'v>> {
    let mut typed = Typed::new();
    let mut parser = Parser::new(Cli::command(), argv);
    while let Some(event) = parser.next_event() {
        if let Event::Flag { flag, .. } = event? {
            typed.insert(flag.name);
        }
    }
    Ok(typed)
}

use Transcriber::{Audar, Cohere, Tinyasr, Wit, Youtube};

/// Transcribers that recognize audio, and so use the audio processing options.
const AUDIO: &[Transcriber] = &[Wit, Cohere, Audar, Tinyasr];

/// Transcribers whose results carry word timings.
const WORD_TIMINGS: &[Transcriber] = &[Wit, Cohere, Tinyasr, Youtube];

/// Options only some transcribers use, with the transcribers that use them. Typing one for any
/// other transcriber is an error.
const USED_BY: &[(&str, &[Transcriber])] = &[
    ("--recursive", AUDIO),
    ("--vad", AUDIO),
    ("--max-chunk", AUDIO),
    ("--merge", AUDIO),
    ("--vad-threshold", AUDIO),
    ("--min-speech-ms", AUDIO),
    ("--min-silence-ms", AUDIO),
    ("--speech-pad-ms", AUDIO),
    ("--pad", AUDIO),
    ("--pad-noise", AUDIO),
    ("--on-chunk-error", AUDIO),
    ("--ffmpeg", AUDIO),
    ("--ffprobe", AUDIO),
    ("--words", WORD_TIMINGS),
    ("--resend-gaps", &[Wit]),
    ("--wit-token", &[Wit]),
    ("--wit-rps", &[Wit]),
    ("--wit-concurrency", &[Wit]),
    ("--wit-attempts", &[Wit]),
    ("--wit-max-audio", &[Wit]),
    ("--wit-endpoint", &[Wit]),
    ("--wit-api-url", &[Wit]),
    ("--wit-api-version", &[Wit]),
    ("--wit-audio", &[Wit]),
    ("--model", &[Cohere, Audar]),
    ("--device", &[Cohere, Audar]),
    ("--threads", &[Cohere, Audar, Tinyasr]),
    ("--model-dir", &[Cohere, Audar, Tinyasr]),
    ("--cohere-batch-size", &[Cohere]),
    ("--cohere-fixed-batches", &[Cohere]),
    ("--audar-mmproj", &[Audar]),
];

/// Fails when an option typed on the command line isn't used by `transcriber`.
fn check_backend_options(transcriber: Transcriber, typed: &Typed) -> Result<(), ValidationError> {
    match USED_BY.iter().find(|(option, users)| {
        !users.contains(&transcriber) && typed.contains(&option["--".len()..])
    }) {
        Some((option, _)) => Err(ValidationError::field(option).reason(format!(
            "isn't used by --transcriber {}",
            transcriber.name()
        ))),
        None => Ok(()),
    }
}

impl Run {
    fn new(args: &Args, typed: &Typed) -> Result<Self, ValidationError> {
        check_backend_options(args.transcriber, typed)?;
        let formats = args.output.formats()?;
        if !WORD_TIMINGS.contains(&args.transcriber)
            && let Some(format) = formats.iter().find(|format| format.is_word_level())
        {
            return Err(ValidationError::field("--format")
                .value(format.to_string())
                .reason(format!(
                    "needs word timings, which --transcriber {} doesn't provide",
                    args.transcriber.name()
                )));
        }
        let output_mode = args.output.mode()?;
        let output = OutputWriter::new()
            .formats(formats)
            .min_words(args.output.min_words)
            .keep_uncompacted(args.output.keep_uncompacted);
        let ytdlp = args
            .tools
            .ytdlp(output_mode.dir().unwrap_or(Path::new(".")))?;
        let audio = |run: AudioRun| Backend::Audio(Box::new(run));
        let backend = match args.transcriber {
            Wit => audio(wit(args, typed)?),
            #[cfg(feature = "cohere")]
            Cohere => audio(cohere(args, typed, output.needs_words())?),
            #[cfg(not(feature = "cohere"))]
            Cohere => return Err(not_built(Cohere, "Cohere", " or use a release archive")),
            #[cfg(feature = "audar")]
            Audar => audio(audar(args, typed)?),
            #[cfg(not(feature = "audar"))]
            Audar => return Err(not_built(Audar, "Audar", " or use a release archive")),
            #[cfg(feature = "tinyasr")]
            Tinyasr => audio(tinyasr(args, typed)?),
            #[cfg(not(feature = "tinyasr"))]
            Tinyasr => return Err(not_built(Tinyasr, "TinyASR", "; that build is GPL-3.0")),
            Youtube => Backend::Youtube(youtube(args)?),
        };
        Ok(Self {
            inputs: args
                .inputs
                .iter()
                .map(|input| Input::parse(input))
                .collect(),
            backend,
            output,
            output_mode,
            ytdlp,
            recursive: args.recursive,
            skip_existing: args.output.skip_existing,
            sample: args.output.sample,
            quiet: args.quiet,
            verbose: args.verbose,
        })
    }
}

/// The error for a transcriber this build leaves out; `transcriber`'s name is also its feature.
#[cfg(not(all(feature = "cohere", feature = "audar", feature = "tinyasr")))]
fn not_built(transcriber: Transcriber, title: &str, note: &str) -> ValidationError {
    let name = transcriber.name();
    ValidationError::field("--transcriber")
        .value(name)
        .reason(format!(
            "this build of tafrigh doesn't include {title}; reinstall with \
             `cargo install tafrigh-cli --features {name}`{note}"
        ))
}

/// The captions backend: one exact language, and only URLs it supports.
fn youtube(args: &Args) -> Result<YoutubeCaptions, ValidationError> {
    let language = args.language.as_deref().ok_or_else(|| {
        ValidationError::field("--language").reason("is required with --transcriber youtube")
    })?;
    let captions = YoutubeCaptions::new(language).map_err(|_| {
        ValidationError::field("--language").reason(
            "expected one language code, such as ar or en-US; patterns and lists are not supported",
        )
    })?;
    if args
        .inputs
        .iter()
        .any(|input| !tafrigh_youtube::is_youtube_url(input))
    {
        return Err(
            ValidationError::field("INPUT").reason("--transcriber youtube requires YouTube URLs")
        );
    }
    Ok(captions)
}

/// How a backend chunks audio unless the command line says otherwise.
#[derive(Clone, Copy)]
struct Chunking {
    /// `--max-chunk`, in seconds.
    max_chunk: f64,
    /// `--merge`.
    merge: bool,
}

/// Wit drops words near chunk edges and returns its own utterances, so short chunks work best.
const WIT_CHUNKING: Chunking = Chunking {
    max_chunk: 15.0,
    merge: false,
};

/// Cohere was more accurate and faster with speech merged into chunks of up to 30 s than with
/// 15 s chunks; each chunk becomes one segment.
#[cfg(feature = "cohere")]
const COHERE_CHUNKING: Chunking = Chunking {
    max_chunk: 30.0,
    merge: true,
};

/// Cohere Transcribe 2.0 batches audio of up to 30 s and runs longer audio alone, so 29 s
/// chunks leave room for the default 0.5 s padding and keep every chunk in the batch.
#[cfg(feature = "cohere")]
const COHERE_V2_CHUNKING: Chunking = Chunking {
    max_chunk: 29.0,
    merge: true,
};

impl Audio {
    /// Decoding, segmentation and chunking from the segmentation options, using `default`
    /// for chunking options that weren't typed.
    fn new(args: &Args, typed: &Typed, default: Chunking) -> Result<Self, ValidationError> {
        let segmentation = &args.segmentation;
        let max_chunk = duration(
            "--max-chunk",
            segmentation.max_chunk.unwrap_or(default.max_chunk),
            Zero::Invalid,
        )?;
        let merge = if typed.contains("merge") {
            segmentation.merge
        } else {
            default.merge
        };
        let pad = duration("--pad", segmentation.pad, Zero::Disables)?;
        let threshold = segmentation
            .vad_threshold
            .unwrap_or_else(|| match segmentation.vad {
                cli::Vad::Silero | cli::Vad::None => SileroConfig::default().threshold,
                cli::Vad::Firered => FireRedConfig::default().threshold,
            });
        if !(0.0..=1.0).contains(&threshold) {
            return Err(ValidationError::field("--vad-threshold")
                .value(threshold.to_string())
                .reason("must be between 0 and 1"));
        }
        let padding = match (segmentation.pad_noise, pad.is_zero()) {
            (Some(dbfs), _) if !dbfs.is_finite() || dbfs > 0.0 => {
                return Err(ValidationError::field("--pad-noise")
                    .value(dbfs.to_string())
                    .reason("must be finite and at most 0 dBFS"));
            }
            (Some(_), true) => {
                return Err(ValidationError::field("--pad-noise")
                    .reason("requires --pad greater than zero"));
            }
            (None, true) => None,
            (Some(dbfs), false) => Some(Padding::white_noise(pad, dbfs)),
            (None, false) => Some(Padding::silence(pad)),
        };
        let chunks = ChunkOptions {
            max_chunk,
            merge,
            padding,
            on_error: segmentation.on_chunk_error.into(),
            max_in_flight: None,
            resend_gaps: None,
        };
        Ok(Self {
            #[cfg(feature = "cohere")]
            default_window: segmentation.max_chunk.is_none(),
            decoder: args.tools.decoder(),
            vad: segmentation.vad,
            threshold,
            min_speech: Duration::from_millis(segmentation.min_speech_ms.into()),
            min_silence: Duration::from_millis(segmentation.min_silence_ms.into()),
            speech_pad: Duration::from_millis(segmentation.speech_pad_ms.into()),
            chunks,
        })
    }

    #[cfg(feature = "cohere")]
    pub fn for_cohere(mut self, v2: bool) -> Self {
        if self.default_window {
            let window = if v2 {
                COHERE_V2_CHUNKING
            } else {
                COHERE_CHUNKING
            };
            self.chunks.max_chunk = Duration::from_secs_f64(window.max_chunk);
        }
        self
    }

    /// Some local models only reveal the appropriate chunk length when loaded.
    /// Use the final limit for both segmentation and recognition.
    fn segmenter(&self) -> SegmenterConfig {
        let Self {
            threshold,
            min_speech,
            min_silence,
            speech_pad,
            ..
        } = *self;
        let max_speech = self.chunks.max_chunk;
        match self.vad {
            cli::Vad::Silero => SegmenterConfig::Silero(SileroConfig {
                threshold,
                min_speech,
                max_speech,
                min_silence,
                speech_pad,
            }),
            cli::Vad::Firered => SegmenterConfig::FireRed(FireRedConfig {
                threshold,
                min_speech,
                max_speech,
                min_silence,
                speech_pad,
            }),
            cli::Vad::None => SegmenterConfig::FixedWindows(max_speech),
        }
    }

    pub fn transcriber(
        self,
        recognizer: impl ChunkRecognizer + 'static,
    ) -> tafrigh::Result<ChunkedTranscriber> {
        let segmenter = self.segmenter().build()?;
        Ok(ChunkedTranscriber::new(segmenter, recognizer, self.chunks)?.with_decoder(self.decoder))
    }

    /// Fails when a chunk plus padding, in the whole samples sent, exceeds the recognizer's
    /// `limit`.
    fn check_limit(&self, limit: Duration, name: &str) -> Result<(), ValidationError> {
        if self.chunks.longest_request() > limit {
            return Err(ValidationError::field("--max-chunk")
                .value(self.chunks.max_chunk.as_secs_f64().to_string())
                .reason(format!(
                    "chunk plus padding exceeds the {limit:?} {name} audio limit"
                )));
        }
        Ok(())
    }
}

/// The Wit backend.
fn wit(args: &Args, typed: &Typed) -> Result<AudioRun, ValidationError> {
    let mut audio = Audio::new(args, typed, WIT_CHUNKING)?;
    let gaps = duration(
        "--resend-gaps",
        args.segmentation.resend_gaps,
        Zero::Disables,
    )?;
    audio.chunks.resend_gaps = (!gaps.is_zero()).then_some(gaps);
    let mut wit = args.wit.config(audio.chunks.longest_request())?;
    wit.ffmpeg.clone_from(&args.tools.ffmpeg);
    wit.language.clone_from(&args.language);
    audio.check_limit(wit.audio_limit(), "Wit")?;
    Ok(AudioRun {
        audio,
        recognizer: Recognizer::Wit(wit),
    })
}

/// The Cohere backend.
#[cfg(feature = "cohere")]
fn cohere(args: &Args, typed: &Typed, word_timings: bool) -> Result<AudioRun, ValidationError> {
    let models = &args.models;
    let model = match model_choice(models, &ModelVariant::ALL.map(ModelVariant::name))? {
        ModelChoice::Variant(variant) => ModelSource::Variant(variant),
        ModelChoice::File(path) => ModelSource::Local(path),
    };
    // A local file gets its architecture-specific default once loaded.
    let chunking = match &model {
        ModelSource::Local(_) => COHERE_V2_CHUNKING,
        ModelSource::Variant(variant) if variant.is_v2() => COHERE_V2_CHUNKING,
        ModelSource::Variant(_) if word_timings => {
            return Err(ValidationError::field("--model")
                .reason("word timings require Cohere Transcribe 2.0 or 2.0 Nano (e.g. v2-q8_0 or v2-nano-q4_k_m)"));
        }
        ModelSource::Variant(_) => COHERE_CHUNKING,
    };
    let mut audio = Audio::new(args, typed, chunking)?;
    if models.cohere_fixed_batches {
        if typed.contains("vad") && !matches!(args.segmentation.vad, cli::Vad::None) {
            return Err(
                ValidationError::field("--cohere-fixed-batches").reason("requires --vad none")
            );
        }
        audio.vad = cli::Vad::None;
    }
    audio.check_limit(tafrigh_cohere::MAX_AUDIO_DURATION, "Cohere")?;
    let language = match args.language.as_deref() {
        None => Language::default(),
        Some(code) => code.parse().map_err(|_| {
            ValidationError::field("--language")
                .value(code)
                .reason("expected ar or en with --transcriber cohere")
        })?,
    };
    if let ModelSource::Variant(variant) = model
        && variant.is_tashkeel()
        && language != Language::Arabic
    {
        return Err(ValidationError::field("--language")
            .value(language.to_string())
            .reason("NAMAA Tashkeel models only support Arabic (ar)"));
    }
    if let Some(size) = models.cohere_batch_size
        && !(1..=MAX_BATCH_SIZE).contains(&size)
    {
        return Err(ValidationError::field("--cohere-batch-size")
            .value(size.to_string())
            .reason(format!("must be between 1 and {MAX_BATCH_SIZE}")));
    }
    let threads = local_threads(models)?;
    let device = device(models)?;
    let mut cohere = CohereConfig::new(model);
    cohere.model_dir.clone_from(&models.model_dir);
    cohere.language = language;
    cohere.device = device;
    cohere.fixed_batches = models.cohere_fixed_batches;
    if let Some(size) = models.cohere_batch_size {
        cohere.batch_size = size;
    }
    cohere.threads = threads;
    Ok(AudioRun {
        audio,
        recognizer: Recognizer::Cohere {
            config: cohere,
            word_timings,
        },
    })
}

/// TinyASR cuts recordings into pieces of at most 20 s itself, so 20 s chunks lose no context;
/// this is also the setting its accuracy was measured with.
#[cfg(feature = "tinyasr")]
const TINYASR_CHUNKING: Chunking = Chunking {
    max_chunk: 20.0,
    merge: true,
};

/// The TinyASR backend.
#[cfg(feature = "tinyasr")]
fn tinyasr(args: &Args, typed: &Typed) -> Result<AudioRun, ValidationError> {
    arabic_only(args)?;
    let audio = Audio::new(args, typed, TINYASR_CHUNKING)?;
    let tinyasr = tafrigh_tinyasr::TinyAsrConfig {
        model_dir: args.models.model_dir.clone(),
        threads: local_threads(&args.models)?,
    };
    Ok(AudioRun {
        audio,
        recognizer: Recognizer::Tinyasr(tinyasr),
    })
}

/// Audar accepts 30 s of audio, so 29 s chunks leave room for the default 0.5 s padding.
#[cfg(feature = "audar")]
const AUDAR_CHUNKING: Chunking = Chunking {
    max_chunk: 29.0,
    merge: true,
};

/// The Audar backend.
#[cfg(feature = "audar")]
fn audar(args: &Args, typed: &Typed) -> Result<AudioRun, ValidationError> {
    use tafrigh_audar::{AudarConfig, ModelSource, ModelVariant};

    arabic_only(args)?;
    let audio = Audio::new(args, typed, AUDAR_CHUNKING)?;
    audio.check_limit(tafrigh_audar::MAX_AUDIO_DURATION, "Audar")?;
    let models = &args.models;
    let model = match model_choice(models, &ModelVariant::ALL.map(ModelVariant::name))? {
        ModelChoice::Variant(variant) => {
            if models.audar_mmproj.is_some() {
                return Err(ValidationError::field("--audar-mmproj").reason(
                    "is only used with a local --model decoder; variants select their matching encoder",
                ));
            }
            ModelSource::Variant(variant)
        }
        ModelChoice::File(decoder) => {
            let mmproj = models.audar_mmproj.as_deref().ok_or_else(|| {
                ValidationError::field("--audar-mmproj")
                    .reason("is required with a local Audar decoder")
            })?;
            let mmproj = gguf_file(
                "--audar-mmproj",
                mmproj,
                "expected an existing BF16 mmproj .gguf file matching the decoder",
            )?;
            ModelSource::Local { decoder, mmproj }
        }
    };
    let audar = AudarConfig {
        model,
        model_dir: models.model_dir.clone(),
        device: device(models)?,
        threads: local_threads(models)?,
    };
    Ok(AudioRun {
        audio,
        recognizer: Recognizer::Audar(audar),
    })
}

/// What `--model` selects for a GGUF backend.
#[cfg(any(feature = "cohere", feature = "audar"))]
enum ModelChoice<V> {
    /// A pinned variant: the backend's default when `--model` is omitted.
    Variant(V),
    /// An existing local `.gguf` file.
    File(std::path::PathBuf),
}

/// `--model` as one of `variants` or, failing that, an existing `.gguf` file.
#[cfg(any(feature = "cohere", feature = "audar"))]
fn model_choice<V: Default + std::str::FromStr>(
    models: &cli::Models,
    variants: &[&str],
) -> Result<ModelChoice<V>, ValidationError> {
    let Some(name) = models.model.as_deref() else {
        return Ok(ModelChoice::Variant(V::default()));
    };
    if let Ok(variant) = name.parse() {
        return Ok(ModelChoice::Variant(variant));
    }
    let reason = format!(
        "expected a variant ({}) or an existing .gguf file",
        variants.join(", ")
    );
    Ok(ModelChoice::File(gguf_file(
        "--model",
        Path::new(name),
        &reason,
    )?))
}

/// `path` given to `flag`, when it names an existing `.gguf` file; otherwise fails with `reason`.
#[cfg(any(feature = "cohere", feature = "audar"))]
fn gguf_file(
    flag: &'static str,
    path: &Path,
    reason: &str,
) -> Result<std::path::PathBuf, ValidationError> {
    if path.is_file()
        && path
            .extension()
            .is_some_and(|extension| extension == "gguf")
    {
        Ok(path.to_owned())
    } else {
        Err(ValidationError::field(flag)
            .value(path.display().to_string())
            .reason(reason))
    }
}

/// Fails unless `--language` is omitted or `ar`, for transcribers that only recognize Arabic.
#[cfg(any(feature = "audar", feature = "tinyasr"))]
fn arabic_only(args: &Args) -> Result<(), ValidationError> {
    match &args.language {
        Some(language) if language != "ar" => Err(ValidationError::field("--language")
            .value(language)
            .reason(format!(
                "expected ar with --transcriber {}",
                args.transcriber.name()
            ))),
        _ => Ok(()),
    }
}

/// `--device` for the GGUF transcribers.
#[cfg(any(feature = "cohere", feature = "audar"))]
fn device(models: &cli::Models) -> Result<tafrigh::models::Device, ValidationError> {
    models.device.parse().map_err(|_| {
        ValidationError::field("--device")
            .value(&models.device)
            .reason("expected auto, cpu, gpu or gpu:N")
    })
}

/// `--threads` for the local transcribers: 0 (automatic) up to this machine's CPU parallelism
/// and the native runtime's limit.
#[cfg(any(feature = "cohere", feature = "audar", feature = "tinyasr"))]
fn local_threads(models: &cli::Models) -> Result<usize, ValidationError> {
    let max_threads = tafrigh::models::available_threads();
    let threads = models.threads.unwrap_or(0);
    if threads > max_threads {
        return Err(ValidationError::field("--threads").value(threads.to_string()).reason(format!(
            "must be 0 (automatic) or at most {max_threads}, limited by available CPU parallelism and the native limit"
        )));
    }
    Ok(threads)
}

/// Whether zero is a valid value for a duration option.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Zero {
    Invalid,
    /// Zero turns the option's feature off.
    Disables,
}

/// `seconds` given to `flag`, as a duration.
fn duration(flag: &'static str, seconds: f64, zero: Zero) -> Result<Duration, ValidationError> {
    match Duration::try_from_secs_f64(seconds) {
        Ok(duration) if zero == Zero::Disables || !duration.is_zero() => Ok(duration),
        _ => Err(ValidationError::field(flag)
            .value(seconds.to_string())
            .reason(match zero {
                Zero::Invalid => "must be finite and positive",
                Zero::Disables => "must be finite and zero or positive",
            })),
    }
}

impl Output {
    /// The destination for `--output-dir` and `--output-mode`.
    pub fn mode(&self) -> Result<OutputMode, ValidationError> {
        match (self.mode, self.dir.clone()) {
            (Some(cli::OutputMode::SideBySide) | None, None) => Ok(OutputMode::SideBySide),
            (Some(cli::OutputMode::TreeToTree) | None, Some(dir)) => {
                Ok(OutputMode::TreeToTree(dir))
            }
            (Some(cli::OutputMode::Flat), Some(dir)) => Ok(OutputMode::Flat(dir)),
            (Some(cli::OutputMode::SideBySide), Some(_)) => {
                Err(ValidationError::field("--output-mode")
                    .value("side-by-side")
                    .reason("cannot be used with --output-dir"))
            }
            (Some(mode @ (cli::OutputMode::TreeToTree | cli::OutputMode::Flat)), None) => {
                Err(ValidationError::field("--output-mode")
                    .value(if mode == cli::OutputMode::Flat {
                        "flat"
                    } else {
                        "tree-to-tree"
                    })
                    .reason("tree-to-tree and flat require --output-dir"))
            }
        }
    }

    /// Selected formats in order, without duplicates, plus word-level ones with `--words`.
    pub(super) fn formats(&self) -> Result<Vec<BuiltinFormat>, ValidationError> {
        let mut formats: Vec<BuiltinFormat> = Vec::new();
        for choice in &self.formats {
            match choice {
                FormatChoice::All => formats.extend(BuiltinFormat::SEGMENT_LEVEL),
                FormatChoice::One(format) => formats.push(*format),
            }
        }
        if self.words {
            let word_formats: Vec<BuiltinFormat> =
                formats.iter().filter_map(|f| f.words()).collect();
            if word_formats.is_empty() {
                return Err(ValidationError::field("--words")
                    .reason("needs at least one of srt, vtt, csv, tsv or json in --format"));
            }
            formats.extend(word_formats);
        }
        let mut seen = HashSet::new();
        formats.retain(|format| seen.insert(*format));
        if formats.is_empty() {
            return Err(ValidationError::field("--format").reason("no output formats given"));
        }
        Ok(formats)
    }
}

impl From<cli::OnChunkError> for tafrigh::OnChunkError {
    fn from(policy: cli::OnChunkError) -> Self {
        match policy {
            cli::OnChunkError::Abort => Self::Abort,
            cli::OnChunkError::Skip => Self::Skip,
        }
    }
}

impl cli::Wit {
    /// The recognizer configuration for requests of up to `request` of audio.
    fn config(&self, request: Duration) -> Result<WitConfig, ValidationError> {
        let rate = self.requests_per_second;
        if !(rate.is_finite() && rate > 0.0) {
            return Err(ValidationError::field("--wit-rps")
                .value(rate.to_string())
                .reason("must be finite and positive"));
        }
        if self.tokens.iter().all(|token| token.trim().is_empty()) {
            return Err(ValidationError::field("--wit-token")
                .reason("at least one nonblank token is required"));
        }
        let at_least_one = |flag| {
            ValidationError::field(flag)
                .value("0")
                .reason("must be at least 1")
        };
        if self.attempts == 0 {
            return Err(at_least_one("--wit-attempts"));
        }
        if self.concurrency == Some(0) {
            return Err(at_least_one("--wit-concurrency"));
        }
        let mut config = WitConfig::new(self.tokens.iter().cloned());
        config.endpoint = self.endpoint.into();
        config.audio_format = self.audio.into();
        config.api_url.clone_from(&self.api_url);
        config.api_version.clone_from(&self.api_version);
        config.requests_per_second = rate;
        config.request_interval().map_err(|err| {
            ValidationError::field("--wit-rps")
                .value(rate.to_string())
                .reason(err.to_string())
        })?;
        config.max_in_flight_per_token = self
            .concurrency
            .unwrap_or_else(|| WitConfig::concurrency_for(rate, request));
        config.max_attempts = self.attempts;
        config.max_audio = self
            .max_audio
            .map(|seconds| duration("--wit-max-audio", seconds, Zero::Invalid))
            .transpose()?;
        config
            .validate()
            .map_err(|e| ValidationError::field("--wit-concurrency").reason(e.to_string()))?;
        Ok(config)
    }
}

impl From<cli::WitAudio> for AudioFormat {
    fn from(audio: cli::WitAudio) -> Self {
        match audio {
            cli::WitAudio::Opus => Self::Opus,
            cli::WitAudio::Wav => Self::Wav,
        }
    }
}

impl From<cli::WitEndpoint> for Endpoint {
    fn from(endpoint: cli::WitEndpoint) -> Self {
        match endpoint {
            cli::WitEndpoint::Dictation => Self::Dictation,
            cli::WitEndpoint::Speech => Self::Speech,
        }
    }
}

impl Tools {
    /// The decoder using the configured ffmpeg and ffprobe.
    pub fn decoder(&self) -> Decoder {
        Decoder::new(&self.ffmpeg, &self.ffprobe)
    }

    /// The yt-dlp source, downloading into `--download-dir` or `output_dir`.
    pub fn ytdlp(&self, output_dir: &Path) -> Result<YtDlp, ValidationError> {
        let download_dir = self.download_dir.as_deref().unwrap_or(output_dir);
        let ytdlp = YtDlp::new(download_dir)
            .program(&self.yt_dlp)
            .save_metadata(self.save_metadata);
        let Some(extra) = &self.yt_dlp_args else {
            return Ok(ytdlp);
        };
        let extra = shell_words::split(extra)
            .map_err(|error| ValidationError::field("--yt-dlp-args").reason(error.to_string()))?;
        Ok(ytdlp.args(extra))
    }
}

/// Checks the external programs this run needs, reporting every unavailable one at once
/// with how to fix it. Only supplied tools are checked: captions need yt-dlp but no decoder.
pub async fn check_tools(decoder: Option<&Decoder>, ytdlp: Option<&YtDlp>) -> anyhow::Result<()> {
    let mut problems = Vec::new();
    if let Some(decoder) = decoder
        && let Err(err) = decoder.check().await
    {
        problems.push(describe_unavailable(
            &err,
            "",
            "https://ffmpeg.org/download.html",
            "--ffmpeg",
        ));
    }
    if let Some(ytdlp) = ytdlp
        && let Err(err) = ytdlp.check().await
    {
        problems.push(describe_unavailable(
            &err,
            " (needed for URLs)",
            "https://github.com/yt-dlp/yt-dlp/wiki/Installation",
            "--yt-dlp",
        ));
    }
    if problems.is_empty() {
        return Ok(());
    }
    let heading = if problems.len() == 1 {
        "a required program is unavailable"
    } else {
        "required programs are unavailable"
    };
    bail!("{heading}:\n{}", problems.join("\n"));
}

/// One line of the unavailable-programs report, e.g.
/// `  - ffmpeg: `ffmpeg` was not found. Install ffmpeg (…) or pass --ffmpeg PATH.`
fn describe_unavailable(err: &tafrigh::Error, note: &str, install: &str, flag: &str) -> String {
    let tafrigh::Error::ToolUnavailable {
        tool,
        program,
        source,
    } = err
    else {
        return format!("  - {}", tafrigh::ErrorChain(err));
    };
    let program = program.display();
    let reason = match source.kind() {
        ErrorKind::NotFound => format!("`{program}` was not found"),
        ErrorKind::PermissionDenied => format!("`{program}` is not executable"),
        _ => format!("`{program}` could not be run ({source})"),
    };
    format!("  - {tool}{note}: {reason}. Install {tool} ({install}) or pass {flag} PATH.")
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use tafrigh::output::Format;

    use crate::cli::{Args, Cli, Command};

    /// Wit transcription arguments with `flags`.
    fn parse(flags: &[&str]) -> anyhow::Result<Args> {
        let mut argv = vec!["tafrigh", "--transcriber", "wit", "-w", "t"];
        argv.extend_from_slice(flags);
        argv.push("x.mp3");
        let argv: Vec<_> = argv.iter().map(std::ffi::OsStr::new).collect();
        let Command::Transcribe(parsed) = Cli::try_parse_from(&argv)
            .map_err(|error| anyhow::anyhow!("{error:?}"))?
            .command
        else {
            panic!("expected transcription");
        };
        Ok(*parsed)
    }

    fn formats(flags: &[&str]) -> anyhow::Result<Vec<String>> {
        Ok(parse(flags)?
            .output
            .formats()
            .map_err(|error| anyhow::anyhow!("{error:?}"))?
            .iter()
            .map(|f| f.extension().to_owned())
            .collect())
    }

    /// The audio backend a run uses for `argv` after the program name.
    fn audio_run(argv: &[&str]) -> super::AudioRun {
        let argv: Vec<_> = std::iter::once("tafrigh")
            .chain(argv.iter().copied())
            .map(std::ffi::OsStr::new)
            .collect();
        let Ok(super::Plan::Transcribe(run)) = super::Plan::parse_from(&argv) else {
            panic!("expected a transcription run");
        };
        let super::Backend::Audio(run) = run.backend else {
            panic!("expected an audio backend");
        };
        *run
    }

    /// The chunk limit and merging a run uses for `argv` after the program name.
    fn chunking(argv: &[&str]) -> (Duration, bool) {
        let chunks = audio_run(argv).audio.chunks;
        (chunks.max_chunk, chunks.merge)
    }

    #[test]
    fn wit_sends_15_second_chunks_without_merging_by_default() {
        let wit = ["x.mp3", "--transcriber", "wit", "-w", "t"];
        assert_eq!(chunking(&wit), (Duration::from_secs(15), false));
        assert_eq!(
            chunking(&[&wit[..], &["--merge", "--max-chunk", "30"]].concat()),
            (Duration::from_secs(30), true)
        );
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn loaded_cohere_window_applies_to_segmentation_and_chunks() {
        use super::SegmenterConfig;

        for vad in ["none", "silero", "firered"] {
            let base = ["x.mp3", "--transcriber", "cohere", "--vad", vad];
            for (flags, v2, seconds) in [
                (vec![], true, 29),
                (vec![], false, 30),
                (vec!["--max-chunk", "17"], true, 17),
            ] {
                let audio = audio_run(&[&base[..], &flags].concat())
                    .audio
                    .for_cohere(v2);
                let window = match audio.segmenter() {
                    SegmenterConfig::Silero(config) => config.max_speech,
                    SegmenterConfig::FireRed(config) => config.max_speech,
                    SegmenterConfig::FixedWindows(window) => window,
                };
                assert_eq!(window, Duration::from_secs(seconds));
                assert_eq!(audio.chunks.max_chunk, window);
            }
        }
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn cohere_merges_speech_up_to_30_seconds_by_default() {
        let cohere = ["x.mp3", "--transcriber", "cohere"];
        assert_eq!(chunking(&cohere), (Duration::from_secs(30), true));
        assert_eq!(
            chunking(&[&cohere[..], &["--no-merge", "--max-chunk", "15"]].concat()),
            (Duration::from_secs(15), false)
        );
        let v2 = [&cohere[..], &["--model", "v2-bf16"]].concat();
        assert_eq!(chunking(&v2), (Duration::from_secs(29), true));
        let nano = [&cohere[..], &["--model", "v2-nano-q4_k_m"]].concat();
        assert_eq!(chunking(&nano), (Duration::from_secs(29), true));
        assert_eq!(
            chunking(&[&v2[..], &["--max-chunk", "20"]].concat()),
            (Duration::from_secs(20), true)
        );
    }

    #[cfg(feature = "tinyasr")]
    #[test]
    fn tinyasr_merges_speech_up_to_20_seconds_without_gap_resends() {
        let tinyasr = ["x.mp3", "--transcriber", "tinyasr"];
        assert_eq!(chunking(&tinyasr), (Duration::from_secs(20), true));
        let run = audio_run(&[&tinyasr[..], &["--threads", "1"]].concat());
        let super::Recognizer::Tinyasr(config) = run.recognizer else {
            panic!("expected TinyASR");
        };
        assert_eq!(config.threads, 1);
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn cohere_aligns_only_for_requested_word_formats() {
        for model in [
            "v2-q8_0",
            "v2-nano-q4_k_m",
            "v2-tashkeel-bf16",
            "v2-nano-tashkeel-bf16",
        ] {
            let base = ["x.mp3", "--transcriber", "cohere", "--model", model];
            assert_eq!(chunking(&base), (Duration::from_secs(29), true));
            for (flags, expected) in [
                (vec![], false),
                (vec!["-f", "all"], false),
                (vec!["-f", "srt", "--words", "--no-words"], false),
                (vec!["-f", "srt", "--words"], true),
                (vec!["-f", "words-json"], true),
                (vec!["-f", "txt,words-csv", "--no-words"], true),
            ] {
                let run = audio_run(&[&base[..], &flags].concat());
                let super::Recognizer::Cohere { word_timings, .. } = run.recognizer else {
                    panic!("expected Cohere");
                };
                assert_eq!(word_timings, expected, "{model} {flags:?}");
            }
        }
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn cohere_batch_and_thread_options_reach_the_recognizer() {
        let run = audio_run(&[
            "x.mp3",
            "--transcriber",
            "cohere",
            "--cohere-batch-size",
            "24",
            "--threads",
            "1",
        ]);
        let super::Recognizer::Cohere { config, .. } = run.recognizer else {
            panic!("expected Cohere");
        };
        assert_eq!(config.batch_size, 24);
        assert_eq!(config.threads, 1);
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn omitted_cohere_knobs_preserve_library_defaults_and_zero_is_automatic() {
        for flags in [vec![], vec!["--threads", "0"]] {
            let run = audio_run(&[vec!["x.mp3", "--transcriber", "cohere"], flags].concat());
            let super::Recognizer::Cohere { config, .. } = run.recognizer else {
                panic!("expected Cohere");
            };
            let defaults = tafrigh_cohere::CohereConfig::default();
            assert_eq!(config.batch_size, defaults.batch_size);
            assert_eq!(config.threads, defaults.threads);
        }
    }

    #[cfg(feature = "audar")]
    #[test]
    fn audar_defaults_and_options_reach_the_recognizer() {
        use tafrigh_audar::{Device, ModelSource, ModelVariant};
        for (flags, variant, device, threads) in [
            (vec![], ModelVariant::TurboQ8, Device::Auto, 0),
            (
                vec![
                    "--model",
                    "flash-q4_k_m",
                    "--device",
                    "cpu",
                    "--threads",
                    "1",
                ],
                ModelVariant::FlashQ4KM,
                Device::Cpu,
                1,
            ),
        ] {
            let run = audio_run(&[vec!["x.mp3", "--transcriber", "audar"], flags].concat());
            let super::Recognizer::Audar(config) = run.recognizer else {
                panic!("expected Audar");
            };
            assert_eq!(config.model, ModelSource::Variant(variant));
            assert_eq!(config.device, device);
            assert_eq!(config.threads, threads);
            assert_eq!(run.audio.chunks.max_chunk, Duration::from_secs(29));
            assert_eq!(run.audio.chunks.longest_request(), Duration::from_secs(30));
            assert!(run.audio.chunks.merge);
            assert!(run.audio.chunks.resend_gaps.is_none());
            assert!(
                matches!(run.audio.segmenter(), super::SegmenterConfig::Silero(config) if (config.threshold - 0.15).abs() < f32::EPSILON)
            );
        }
        assert_eq!(
            chunking(&[
                "x.mp3",
                "--transcriber",
                "audar",
                "--no-merge",
                "--max-chunk",
                "15"
            ]),
            (Duration::from_secs(15), false)
        );
    }

    /// The Wit recognizer settings for Wit arguments with `flags`.
    #[allow(
        irrefutable_let_patterns,
        reason = "Wit is the only recognizer without features"
    )]
    fn wit_config(flags: &[&str]) -> super::WitConfig {
        let run = super::wit(&parse(flags).unwrap(), &super::Typed::new()).unwrap();
        let super::Recognizer::Wit(config) = run.recognizer else {
            panic!("expected Wit");
        };
        config
    }

    #[test]
    fn sends_opus_encoded_by_the_configured_ffmpeg_unless_asked_for_wav() {
        let wit = wit_config;
        let opus = wit(&["--ffmpeg", "/opt/ffmpeg/bin/ffmpeg"]);
        assert_eq!(opus.audio_format, super::AudioFormat::Opus);
        assert_eq!(opus.ffmpeg, std::path::Path::new("/opt/ffmpeg/bin/ffmpeg"));
        let wav = wit(&["--wit-audio", "wav"]);
        assert_eq!(wav.audio_format, super::AudioFormat::Wav);
    }

    #[test]
    fn describes_unavailable_programs() {
        let missing = tafrigh::Error::ToolUnavailable {
            tool: "ffmpeg",
            program: "ffmpeg".into(),
            source: std::io::ErrorKind::NotFound.into(),
        };
        assert_eq!(
            super::describe_unavailable(&missing, "", "https://ffmpeg.org", "--ffmpeg"),
            "  - ffmpeg: `ffmpeg` was not found. Install ffmpeg (https://ffmpeg.org) or pass \
             --ffmpeg PATH."
        );
    }

    #[test]
    fn omitted_wit_options_keep_the_library_defaults() {
        let config = wit_config(&[]);
        let defaults = super::WitConfig::new(["t"]);
        assert_eq!(config.endpoint, defaults.endpoint);
        assert_eq!(config.audio_format, defaults.audio_format);
        assert_eq!(config.api_url, defaults.api_url);
        assert_eq!(config.api_version, defaults.api_version);
        assert_eq!(
            config.requests_per_second.to_bits(),
            defaults.requests_per_second.to_bits()
        );
        assert_eq!(config.max_attempts, defaults.max_attempts);
        assert_eq!(config.max_audio, defaults.max_audio);
    }

    #[test]
    fn expands_and_dedups_formats() {
        assert_eq!(
            formats(&["-f", "srt,all,txt"]).unwrap(),
            ["srt", "txt", "vtt", "csv", "tsv", "json"]
        );
        assert_eq!(
            formats(&["-f", "srt,txt", "--words"]).unwrap(),
            ["srt", "txt", "words.srt"]
        );
        assert!(formats(&["-f", "txt", "--words"]).is_err());
    }
}

#[cfg(test)]
mod vad_tests {
    use super::*;

    fn audio(extra: &[&str]) -> Audio {
        let mut argv = vec![
            "tafrigh",
            "recording.wav",
            "--transcriber",
            "wit",
            "--wit-token",
            "test-token",
        ];
        argv.extend_from_slice(extra);
        let argv: Vec<_> = argv.into_iter().map(OsStr::new).collect();
        let Plan::Transcribe(run) = Plan::parse_from(&argv).unwrap() else {
            panic!("transcription plan")
        };
        let Backend::Audio(run) = run.backend else {
            panic!("audio plan")
        };
        run.audio
    }

    #[test]
    fn detector_defaults_are_independent() {
        let SegmenterConfig::Silero(config) = audio(&[]).segmenter() else {
            panic!("default Silero")
        };
        assert_eq!(config, SileroConfig::default());
        let SegmenterConfig::FireRed(config) = audio(&["--vad", "firered"]).segmenter() else {
            panic!("FireRed")
        };
        assert_eq!(config, FireRedConfig::default());
        assert!(matches!(
            audio(&["--vad", "none"]).segmenter(),
            SegmenterConfig::FixedWindows(_)
        ));
    }

    #[test]
    fn explicit_vad_settings_apply_to_firered() {
        let configured = audio(&[
            "--vad",
            "firered",
            "--vad-threshold",
            "0.7",
            "--min-speech-ms",
            "200",
            "--min-silence-ms",
            "400",
            "--speech-pad-ms",
            "80",
            "--max-chunk",
            "12",
            "--merge",
        ]);
        let SegmenterConfig::FireRed(config) = configured.segmenter() else {
            panic!("FireRed")
        };
        assert_eq!(
            config,
            FireRedConfig {
                threshold: 0.7,
                min_speech: Duration::from_millis(200),
                min_silence: Duration::from_millis(400),
                speech_pad: Duration::from_millis(80),
                max_speech: Duration::from_secs(12),
            }
        );
        assert!(configured.chunks.merge);
        assert_eq!(configured.chunks.max_chunk, Duration::from_secs(12));
        let SegmenterConfig::Silero(config) =
            audio(&["--vad", "silero", "--vad-threshold", "0.7"]).segmenter()
        else {
            panic!("Silero")
        };
        assert_eq!(
            config,
            SileroConfig {
                threshold: 0.7,
                ..Default::default()
            }
        );
    }
}
