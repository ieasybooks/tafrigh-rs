//! Streaming `FireRedVAD` on tract, with Kaldi filterbanks and Silero's timestamp rules.
//!
//! Every recording starts with a fresh cache. Complete 25 ms windows produce probabilities
//! at 10 ms intervals; incomplete windows at EOF are discarded (Kaldi's snipped edges).

mod features;
#[cfg(test)]
mod golden_tests;
mod model;

use std::time::Duration;

use features::HOP_SAMPLES;
pub use model::FireRedModel;

use super::timestamps::TimestampParams;
use super::vad::{Settings, VadSession};
use super::{SegmentationSession, Segmenter};
use crate::Result;

/// Speech detection settings for streaming `FireRedVAD`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FireRedConfig {
    /// Speech probability at or above which a frame counts as speech (default 0.4).
    pub threshold: f32,
    /// Shortest speech kept.
    pub min_speech: Duration,
    /// Longest span. Longer speech is split at its longest pause.
    pub max_speech: Duration,
    /// Silence that ends a span.
    pub min_silence: Duration,
    /// Padding on each side of a span.
    pub speech_pad: Duration,
}

impl Default for FireRedConfig {
    fn default() -> Self {
        Self {
            threshold: 0.4,
            min_speech: Duration::from_millis(500),
            max_speech: Duration::from_secs(15),
            min_silence: Duration::from_millis(300),
            speech_pad: Duration::from_millis(250),
        }
    }
}

impl FireRedConfig {
    /// The timestamp rules these settings stand for, once checked.
    fn timestamp_params(&self) -> Result<TimestampParams> {
        Settings {
            frame_samples: HOP_SAMPLES,
            threshold: self.threshold,
            min_speech: self.min_speech,
            max_speech: self.max_speech,
            min_silence: self.min_silence,
            speech_pad: self.speech_pad,
        }
        .timestamp_params()
    }
}

/// Segments recordings with the official streaming `FireRedVAD` model.
#[derive(Debug, Clone)]
pub struct FireRedSegmenter {
    model: FireRedModel,
    params: TimestampParams,
}

impl FireRedSegmenter {
    /// Uses the bundled model and normalization statistics.
    pub fn new(config: FireRedConfig) -> Result<Self> {
        let params = config.timestamp_params()?;
        Ok(Self {
            model: FireRedModel::bundled()?,
            params,
        })
    }

    /// Uses an already loaded model, shared with other segmenters if desired.
    pub fn with_model(model: FireRedModel, config: FireRedConfig) -> Result<Self> {
        Ok(Self {
            model,
            params: config.timestamp_params()?,
        })
    }
}

impl Segmenter for FireRedSegmenter {
    fn begin(&self) -> Result<Box<dyn SegmentationSession>> {
        Ok(Box::new(VadSession::new(
            self.model.stream()?,
            &self.params,
        )))
    }
}
