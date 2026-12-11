//! Local [TinyASR](https://github.com/dkaraush/tinyasr) Arabic speech recognition on the CPU.
//!
//! [`TinyAsrRecognizer`] implements [`tafrigh::ChunkRecognizer`]. It accepts tafrigh's mono 16 kHz
//! chunks and returns punctuated Arabic with word timings: each sentence-sized piece TinyASR
//! decodes becomes one utterance. Decoding, speech detection, padding and output formats stay in
//! tafrigh. Chunks run in parallel, one CPU thread each, up to [`TinyAsrConfig::threads`].
//!
//! The Arabic model and TinyASR's Silero VAD (which it uses to find pauses inside a chunk) are
//! downloaded on first use into [`tafrigh::models::default_model_dir`], pinned by size and
//! SHA-256.
//!
//! TinyASR and its models are licensed under the GPL-3.0-or-later, and so is this crate:
//! programs distributed with it must be GPL-compatible.
//!
//! ```no_run
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! use tafrigh_tinyasr::{TinyAsrConfig, TinyAsrRecognizer};
//!
//! let recognizer = TinyAsrRecognizer::load(TinyAsrConfig::default()).await?;
//! println!("{} chunks at once", recognizer.threads());
//! # Ok(())
//! # }
//! ```

mod error;
mod model;
mod recognizer;

pub use error::TinyAsrError;
pub use model::{DownloadProgress, MODEL_REVISION};
pub use recognizer::{TinyAsrConfig, TinyAsrRecognizer};
pub use tafrigh::models::MAX_THREADS;
