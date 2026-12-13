use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;
use std::time::Duration;

use tafrigh::models::{Device, MAX_THREADS};

use crate::{CohereError, ModelSource};

/// Largest supported GPU batch.
pub const MAX_BATCH_SIZE: usize = 64;

/// The model's two supported language hints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Language {
    /// Arabic, including Arabic-English code switching.
    #[default]
    Arabic,
    /// English.
    English,
}

impl Language {
    /// The ISO language code sent to the model.
    pub fn code(self) -> &'static str {
        match self {
            Self::Arabic => "ar",
            Self::English => "en",
        }
    }
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl FromStr for Language {
    type Err = CohereError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "ar" => Ok(Self::Arabic),
            "en" => Ok(Self::English),
            _ => Err(CohereError::Config(format!(
                "unsupported Cohere language {value:?}; expected ar or en"
            ))),
        }
    }
}

/// Settings for [`crate::CohereRecognizer`].
#[derive(Debug, Clone)]
pub struct CohereConfig {
    /// A model variant (`Q8_0` by default) or a local GGUF file.
    pub model: ModelSource,
    /// Override the platform's `tafrigh/models` cache directory.
    pub model_dir: Option<PathBuf>,
    /// Language hint; Arabic by default.
    pub language: Language,
    /// Compute device; GPU when available, otherwise CPU by default.
    pub device: Device,
    /// Maximum concurrent requests in a GPU batch; 8 by default. CPU uses one at a time.
    pub batch_size: usize,
    /// Group consecutive chunks of one recording, flush at EOF and log the model digest.
    pub fixed_batches: bool,
    /// Maximum time to collect a partial GPU batch; 10 ms by default.
    pub batch_wait: Duration,
    /// Native inference threads, at most [`MAX_THREADS`]. 0, the default, uses available CPU
    /// parallelism minus two on a GPU (at least one), or at most eight threads on CPU.
    /// Automatic counts respect [`std::thread::available_parallelism`] and the native limit.
    /// This is not a limit on all process threads; single-chunk mel preprocessing selects
    /// its own native thread count.
    pub threads: usize,
}

impl Default for CohereConfig {
    fn default() -> Self {
        Self {
            model: ModelSource::default(),
            model_dir: None,
            language: Language::default(),
            device: Device::default(),
            batch_size: 8,
            fixed_batches: false,
            batch_wait: Duration::from_millis(10),
            threads: 0,
        }
    }
}

impl CohereConfig {
    /// A variant name or local model with Arabic decoding and automatic device selection.
    pub fn new(model: impl Into<ModelSource>) -> Self {
        Self {
            model: model.into(),
            ..Self::default()
        }
    }

    pub(crate) fn validate(&self) -> Result<(), CohereError> {
        if let ModelSource::Variant(variant) = self.model
            && variant.is_tashkeel()
            && self.language != Language::Arabic
        {
            return Err(CohereError::Config(
                "NAMAA Tashkeel models only support Arabic (ar)".into(),
            ));
        }
        if self.batch_size == 0 || self.batch_size > MAX_BATCH_SIZE {
            return Err(CohereError::Config(format!(
                "batch_size must be between 1 and {MAX_BATCH_SIZE}"
            )));
        }
        if self.threads > MAX_THREADS {
            return Err(CohereError::Config(format!(
                "threads must not exceed {MAX_THREADS}"
            )));
        }
        if self.batch_wait > Duration::from_secs(1) {
            return Err(CohereError::Config(
                "batch_wait must not exceed one second".into(),
            ));
        }
        if let ModelSource::Local(path) = &self.model
            && path.extension().is_none_or(|extension| extension != "gguf")
        {
            return Err(CohereError::Config(
                "the local model must be a .gguf file".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tashkeel_requires_arabic() {
        for variant in crate::ModelVariant::ALL {
            let mut config = CohereConfig::new(variant);
            config.validate().unwrap();
            config.language = Language::English;
            assert_eq!(config.validate().is_err(), variant.is_tashkeel());
        }
    }

    #[test]
    fn parses_only_supported_languages() {
        for language in ["ar", "en"] {
            assert_eq!(language.parse::<Language>().unwrap().to_string(), language);
        }
        assert!("fr".parse::<Language>().is_err());
    }

    #[test]
    fn validates_configuration_before_loading() {
        let mut config = CohereConfig::new("model.gguf");
        config.validate().unwrap();
        config.batch_size = 0;
        assert!(config.validate().is_err());
        config.batch_size = 65;
        assert!(config.validate().is_err());
        config.batch_size = 8;
        config.threads = usize::MAX;
        assert!(config.validate().is_err());
        config.threads = 0;
        config.model = "model.bin".into();
        assert!(config.validate().is_err());
    }

    #[test]
    fn accepts_batch_and_thread_boundaries() {
        let mut config = CohereConfig::default();
        for batch_size in [1, MAX_BATCH_SIZE] {
            config.batch_size = batch_size;
            for threads in [0, 1, MAX_THREADS] {
                config.threads = threads;
                config.validate().unwrap();
            }
        }
        config.threads = MAX_THREADS + 1;
        assert!(config.validate().is_err());
    }
}
