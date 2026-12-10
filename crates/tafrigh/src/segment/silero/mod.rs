//! Silero VAD v6 segmenter.
//!
//! Speech probabilities come from the bundled Silero v6 network running on tract; spans follow
//! Silero 6.2.1's rules. When speech runs longer than the maximum, it is cut at the longest
//! pause inside it rather than mid-word.

#[cfg(test)]
mod golden_tests;
mod model;

#[cfg(test)]
use super::timestamps;
use super::timestamps::TimestampParams;
pub use model::SileroModel;

use std::time::Duration;

use super::vad::{Settings, VadSession};
use super::{SegmentationSession, Segmenter};
use crate::Result;

/// Samples per Silero frame at 16 kHz.
const WINDOW_SAMPLES: usize = 512;
/// Samples of the previous frame prepended to each frame.
const CONTEXT_SAMPLES: usize = 64;

/// Settings tuned for chunked cloud recognition. Durations below the longest span are used
/// in whole milliseconds, as in Silero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SileroConfig {
    /// Speech probability at or above which a frame counts as speech.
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

impl Default for SileroConfig {
    /// The threshold is 0.15 rather than Silero's 0.5: at 0.5, Silero scores some Quran
    /// recitation, especially melodic recitation, as silence, so it never reaches the recognizer.
    fn default() -> Self {
        Self {
            threshold: 0.15,
            min_speech: Duration::from_millis(500),
            max_speech: Duration::from_secs(15),
            min_silence: Duration::from_millis(300),
            speech_pad: Duration::from_millis(250),
        }
    }
}

impl SileroConfig {
    /// The timestamp rules these settings stand for, once checked.
    fn timestamp_params(&self) -> Result<TimestampParams> {
        Settings {
            frame_samples: WINDOW_SAMPLES,
            threshold: self.threshold,
            min_speech: self.min_speech,
            max_speech: self.max_speech,
            min_silence: self.min_silence,
            speech_pad: self.speech_pad,
        }
        .timestamp_params()
    }
}

/// Segments with Silero VAD v6.
#[derive(Debug, Clone)]
pub struct SileroSegmenter {
    model: SileroModel,
    params: TimestampParams,
}

impl SileroSegmenter {
    /// Uses the bundled model.
    pub fn new(config: SileroConfig) -> Result<Self> {
        let params = config.timestamp_params()?;
        Ok(Self {
            model: SileroModel::bundled()?,
            params,
        })
    }

    /// Uses an already loaded model, e.g. one shared with other segmenters.
    pub fn with_model(model: SileroModel, config: SileroConfig) -> Result<Self> {
        Ok(Self {
            model,
            params: config.timestamp_params()?,
        })
    }
}

impl Segmenter for SileroSegmenter {
    fn begin(&self) -> Result<Box<dyn SegmentationSession>> {
        Ok(Box::new(VadSession::new(
            self.model.stream()?,
            &self.params,
        )))
    }
}
