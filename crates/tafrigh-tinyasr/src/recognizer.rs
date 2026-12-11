use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use tafrigh::audio::AudioChunk;
use tafrigh::{BoxError, ChunkRecognizer, Recognition, Utterance, Word};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::model::{DownloadProgress, fetch};
use crate::{MAX_THREADS, TinyAsrError};

/// The model's language, and the only one tafrigh uses it for.
const LANGUAGE: &str = "ar";

/// Settings for [`TinyAsrRecognizer`].
#[derive(Debug, Clone, Default)]
pub struct TinyAsrConfig {
    /// Override the platform's `tafrigh/models` cache directory.
    pub model_dir: Option<PathBuf>,
    /// Chunks recognized at once, each on one CPU thread, at most [`MAX_THREADS`]. 0, the
    /// default, uses the available CPU parallelism.
    pub threads: usize,
}

/// Loaded TinyASR models. Clones share the models and the limit on chunks at once.
#[derive(Clone)]
pub struct TinyAsrRecognizer {
    models: Arc<tinyasr::Models>,
    permits: Arc<Semaphore>,
    threads: usize,
}

impl std::fmt::Debug for TinyAsrRecognizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TinyAsrRecognizer")
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

impl TinyAsrRecognizer {
    /// Downloads the models if needed and loads them. Requires a Tokio runtime.
    pub async fn load(config: TinyAsrConfig) -> Result<Self, TinyAsrError> {
        Self::load_with_progress(config, |_| {}).await
    }

    /// Like [`Self::load`], reporting download byte counts to a callback. Cached files do not
    /// invoke it.
    pub async fn load_with_progress(
        config: TinyAsrConfig,
        progress: impl Fn(DownloadProgress) + Send + Sync,
    ) -> Result<Self, TinyAsrError> {
        if config.threads > MAX_THREADS {
            return Err(TinyAsrError::Config(format!(
                "threads must not exceed {MAX_THREADS}"
            )));
        }
        let bytes = fetch(config.model_dir.as_deref(), &progress).await?;
        let models = tokio::task::spawn_blocking(move || {
            tinyasr::Models::load(tinyasr::Files {
                asr: &bytes.asr,
                vad: &bytes.vad,
            })
        })
        .await?
        .map_err(TinyAsrError::Load)?;
        let threads = match config.threads {
            0 => std::thread::available_parallelism()
                .map_or(1, std::num::NonZero::get)
                .min(MAX_THREADS),
            threads => threads,
        };
        Ok(Self {
            models: Arc::new(models),
            permits: Arc::new(Semaphore::new(threads)),
            threads,
        })
    }

    /// Chunks recognized at once, after automatic selection.
    pub fn threads(&self) -> usize {
        self.threads
    }
}

#[async_trait]
impl ChunkRecognizer for TinyAsrRecognizer {
    async fn recognize(&self, chunk: &AudioChunk) -> Result<Recognition, BoxError> {
        // Holding a permit before converting bounds the float copies to the chunks running.
        let permit = Arc::clone(&self.permits).acquire_owned().await?;
        let pcm = chunk.pcm_f32();
        let models = Arc::clone(&self.models);
        let pieces = run_holding(permit, move || {
            tinyasr::Transcription::new(&models, &pcm, &[LANGUAGE], tinyasr::DEFAULT_BEAM)
                .collect::<Vec<_>>()
        })
        .await?;
        Ok(recognition(pieces))
    }

    fn max_in_flight(&self) -> usize {
        self.threads
    }
}

/// Runs `work` on a blocking thread that keeps `permit` until `work` returns. Tokio can't stop a
/// started blocking task, so a caller that stops waiting must not free its permit early.
async fn run_holding<T: Send + 'static>(
    permit: OwnedSemaphorePermit,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, TinyAsrError> {
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        work()
    })
    .await
    .map_err(TinyAsrError::Task)
}

/// One utterance per decoded piece, with TinyASR's word times (seconds from the start of the
/// chunk audio, as tafrigh expects).
fn recognition(pieces: Vec<Vec<tinyasr::Word>>) -> Recognition {
    let utterances = pieces
        .into_iter()
        .filter(|piece| !piece.is_empty())
        .map(|piece| {
            let mut text = String::new();
            for word in &piece {
                if !text.is_empty() && !word.join {
                    text.push(' ');
                }
                text.push_str(&word.text);
            }
            let words = piece
                .into_iter()
                .map(|word| Word {
                    start: f64::from(word.start),
                    end: f64::from(word.end),
                    text: word.text,
                    confidence: None,
                })
                .collect();
            Utterance { text, words }
        })
        .collect();
    Recognition { utterances }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start: f32, end: f32, join: bool) -> tinyasr::Word {
        tinyasr::Word {
            text: text.into(),
            start,
            end,
            join,
        }
    }

    #[test]
    fn too_many_threads_fail_before_any_download() {
        let missing = std::env::temp_dir().join("tafrigh-tinyasr-no-such-model-dir");
        let config = TinyAsrConfig {
            model_dir: Some(missing.clone()),
            threads: MAX_THREADS + 1,
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let error = runtime
            .block_on(TinyAsrRecognizer::load(config))
            .unwrap_err();
        assert!(matches!(error, TinyAsrError::Config(_)), "{error}");
        assert!(!missing.exists());
    }

    #[test]
    fn a_cancelled_call_keeps_its_permit_until_its_work_ends() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        runtime.block_on(async {
            let permits = Arc::new(Semaphore::new(1));
            let (started, has_started) = tokio::sync::oneshot::channel();
            let (finish, finishing) = std::sync::mpsc::channel::<()>();
            let permit = Arc::clone(&permits).acquire_owned().await.unwrap();
            let caller = tokio::spawn(run_holding(permit, move || {
                started.send(()).unwrap();
                finishing.recv().unwrap();
            }));
            has_started.await.unwrap();
            caller.abort();
            assert!(caller.await.unwrap_err().is_cancelled());
            assert!(permits.try_acquire().is_err(), "the work is still running");
            finish.send(()).unwrap();
            drop(permits.acquire().await.unwrap());
        });
    }

    #[test]
    fn each_piece_is_an_utterance_with_its_word_times() {
        let recognition = recognition(vec![
            vec![word("بسم", 0.5, 0.9, false), word("الله.", 1.0, 1.4, false)],
            vec![],
            vec![word("قال", 2.0, 2.3, false), word("،", 2.3, 2.3, true)],
        ]);
        let texts: Vec<_> = recognition
            .utterances
            .iter()
            .map(|u| u.text.as_str())
            .collect();
        assert_eq!(texts, ["بسم الله.", "قال،"]);
        let first = &recognition.utterances[0].words;
        assert_eq!((first[1].start, first[1].end), (1.0, f64::from(1.4f32)));
        assert_eq!(first[1].text, "الله.");
    }
}
