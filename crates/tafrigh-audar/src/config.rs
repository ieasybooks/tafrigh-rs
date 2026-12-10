use std::path::PathBuf;

use tafrigh::models::{Device, MAX_THREADS};

use crate::{AudarError, ModelSource};

/// Settings for [`crate::AudarRecognizer`].
#[derive(Debug, Clone, Default)]
pub struct AudarConfig {
    /// Pinned model variant (Turbo `Q8_0` by default), or a local decoder and projector.
    pub model: ModelSource,
    /// Override the platform's `tafrigh/models` cache directory.
    pub model_dir: Option<PathBuf>,
    /// Compute device; defaults to automatic GPU selection with CPU fallback.
    pub device: Device,
    /// Threads for decoding, prefill and audio encoding. Zero uses available CPU parallelism,
    /// capped at [`MAX_THREADS`]. This is not a limit on all process threads.
    pub threads: usize,
}

impl AudarConfig {
    /// Select a model with Arabic decoding and automatic device selection.
    pub fn new(model: impl Into<ModelSource>) -> Self {
        Self {
            model: model.into(),
            ..Self::default()
        }
    }

    /// Use local GGUF decoder and audio projector files without downloading or copying them.
    pub fn local(decoder: impl Into<PathBuf>, mmproj: impl Into<PathBuf>) -> Self {
        Self::new(ModelSource::Local {
            decoder: decoder.into(),
            mmproj: mmproj.into(),
        })
    }

    /// Check settings without loading models or accessing the network.
    pub fn validate(&self) -> Result<(), AudarError> {
        if self.threads > MAX_THREADS {
            return Err(AudarError::Config(format!(
                "threads must not exceed {MAX_THREADS}"
            )));
        }
        if let ModelSource::Local { decoder, mmproj } = &self.model {
            for (name, file) in [("decoder", decoder), ("mmproj", mmproj)] {
                if file.extension().is_none_or(|extension| extension != "gguf") {
                    return Err(AudarError::Config(format!(
                        "the local {name} must be a .gguf file"
                    )));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_threads_and_both_local_files() {
        let mut config = AudarConfig::local("decoder.gguf", "mmproj.gguf");
        for threads in [0, 1, MAX_THREADS] {
            config.threads = threads;
            config.validate().unwrap();
        }
        config.threads = MAX_THREADS + 1;
        assert!(config.validate().is_err());
        config.threads = 0;
        assert!(
            AudarConfig::local("decoder.bin", "mmproj.gguf")
                .validate()
                .is_err()
        );
        assert!(
            AudarConfig::local("decoder.gguf", "mmproj.bin")
                .validate()
                .is_err()
        );
    }
}
