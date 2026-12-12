//! Local [Cohere Transcribe Arabic 07-2026](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026)
//! (V1), [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (V2),
//! [2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) and NAMAA Tashkeel 3
//! speech recognition through transcribe.cpp.
//!
//! [`CohereRecognizer`] implements [`tafrigh::ChunkRecognizer`]. It accepts mono 16 kHz
//! PCM chunks and returns punctuated Arabic or English text. The two NAMAA variants
//! generate Arabic letters and diacritics together. For V2 and Nano, use
//! [`CohereRecognizer::load_with_word_timings`] to request word alignment. Decoding,
//! Silero VAD, padding and output formats stay in tafrigh. Each recognized chunk becomes
//! one segment. Chunks including padding must not exceed [`MAX_AUDIO_DURATION`] (31 seconds).
//! Longer input can silently lose text even though the native encoder accepts it.
//!
//! Concurrent requests share one model and session. GPU requests are collected into bounded
//! batches; CPU requests run individually. Loading and inference run on blocking threads.
//! The `cuda` feature enables NVIDIA GPUs; the bundled runtime enables Metal on Apple by default.
//! Building requires `CMake` and a C++ compiler. Model weights are not bundled.
//!
//! Select a pinned [`ModelVariant`] (V1 `Q8_0` by default, `v2-` for V2, `v2-nano-` for Nano)
//! or a [`ModelSource::Local`] file. All models stop a chunk that starts repeating itself
//! and keep the text before the repeats.
//! Variants download on first use into [`tafrigh::models::default_model_dir`], with streaming SHA-256
//! verification before publication. [`CohereConfig::model_dir`] overrides the cache location;
//! [`CohereRecognizer::load_with_progress`] reports bytes for a progress bar.
//!
//! ```no_run
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! use tafrigh_cohere::{CohereConfig, CohereRecognizer};
//!
//! let recognizer = CohereRecognizer::load(CohereConfig::new("model.gguf")).await?;
//! println!("Using {}", recognizer.backend());
//! # Ok(())
//! # }
//! ```

mod config;
mod error;
mod model;
mod recognizer;
mod tashkeel;

pub use config::{CohereConfig, Language, MAX_BATCH_SIZE};
pub use error::CohereError;
pub use model::{
    DownloadProgress, MODEL_REVISION, ModelMetadata, ModelSource, ModelVariant,
    TASHKEEL_MODEL_REVISION, TASHKEEL_NANO_MODEL_REVISION, V2_MODEL_REVISION,
    V2_NANO_MODEL_REVISION,
};
pub use recognizer::{CohereRecognizer, MAX_AUDIO_DURATION};
pub use tafrigh::models::{Device, MAX_THREADS};
