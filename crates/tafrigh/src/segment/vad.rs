//! What the Silero and `FireRed` segmenters share: turning their settings into Silero's timestamp
//! rules, and the streaming session that applies those rules to a model's frame probabilities.

use std::time::Duration;

use super::timestamps::{StreamingTimestamps, TimestampParams};
use super::{SegmentationSession, SpeechSpan};
use crate::audio::SAMPLE_RATE;
use crate::{Error, Result};

/// A detector's settings, for a model that gives one probability every `frame_samples`.
pub(super) struct Settings {
    pub frame_samples: usize,
    pub threshold: f32,
    pub min_speech: Duration,
    pub max_speech: Duration,
    pub min_silence: Duration,
    pub speech_pad: Duration,
}

impl Settings {
    /// The timestamp rules these settings stand for, once checked. Durations below the longest
    /// span are used in whole milliseconds, as in Silero.
    pub fn timestamp_params(&self) -> Result<TimestampParams> {
        if !(0.0..=1.0).contains(&self.threshold) {
            return Err(Error::Config(
                "VAD threshold must be between 0 and 1".into(),
            ));
        }
        let millis = |duration: Duration| u32::try_from(duration.as_millis()).unwrap_or(u32::MAX);
        let params = TimestampParams {
            frame_samples: self.frame_samples,
            threshold: self.threshold,
            min_speech_ms: millis(self.min_speech),
            max_speech_s: self.max_speech.as_secs_f64(),
            min_silence_ms: millis(self.min_silence),
            speech_pad_ms: millis(self.speech_pad),
            ..TimestampParams::default()
        };
        // A split span holds at least one frame plus the padding on both sides.
        let rate = f64::from(SAMPLE_RATE);
        let min_span = (self.frame_samples as f64
            + 2.0 * f64::from(params.speech_pad_ms) * rate / 1000.0)
            / rate;
        if params.max_speech_s <= min_span {
            return Err(Error::Config(format!(
                "maximum speech duration must be above {min_span:.3}s"
            )));
        }
        Ok(params)
    }
}

/// A speech model's frame probabilities, fed one recording in pieces.
pub(super) trait Probabilities: Send {
    /// Feeds samples, appending the probabilities of the frames they complete.
    fn push(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<()>;

    /// Appends the probabilities of whatever the end of the recording leaves buffered.
    fn finish(&mut self, out: &mut Vec<f32>) -> Result<()>;
}

/// Silero's timestamp rules over a model's probabilities, for one recording.
pub(super) struct VadSession<P> {
    probs: P,
    timestamps: StreamingTimestamps,
    scratch: Vec<f32>,
    samples: usize,
    max_samples: usize,
}

impl<P: Probabilities> VadSession<P> {
    pub fn new(probs: P, params: &TimestampParams) -> Self {
        Self {
            probs,
            timestamps: StreamingTimestamps::new(params),
            scratch: Vec::new(),
            samples: 0,
            max_samples: (params.max_speech_s * f64::from(SAMPLE_RATE)) as usize,
        }
    }

    fn apply(&mut self, out: &mut Vec<SpeechSpan>) -> Result<()> {
        if let Some(p) = self.scratch.iter().find(|p| !(0.0..=1.0).contains(*p)) {
            return Err(Error::Vad(format!("invalid speech probability {p}").into()));
        }
        self.timestamps.push(&self.scratch, out);
        Ok(())
    }
}

impl<P: Probabilities> SegmentationSession for VadSession<P> {
    fn push(&mut self, samples: &[f32], out: &mut Vec<SpeechSpan>) -> Result<()> {
        self.samples += samples.len();
        self.scratch.clear();
        self.probs.push(samples, &mut self.scratch)?;
        self.apply(out)
    }

    fn finish(&mut self, out: &mut Vec<SpeechSpan>) -> Result<()> {
        self.scratch.clear();
        self.probs.finish(&mut self.scratch)?;
        self.apply(out)?;
        let mut last = Vec::new();
        self.timestamps.finish(self.samples, &mut last);
        // A model whose last frame reaches past its stride (`FireRed`'s 25 ms window at a 10 ms
        // stride) can end a span beyond the longest span; split it so every sample is kept.
        for span in last {
            for start in (span.start..span.end).step_by(self.max_samples) {
                out.push(SpeechSpan {
                    start,
                    end: start.saturating_add(self.max_samples).min(span.end),
                });
            }
        }
        Ok(())
    }

    fn retain_from(&self) -> usize {
        self.timestamps.retain_from()
    }
}
