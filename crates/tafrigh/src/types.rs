use serde::{Deserialize, Serialize};

/// Subtitle timestamps, including the resolution used to detect collapsed words.
pub(crate) fn timestamp_millis(seconds: f64) -> u64 {
    (seconds.max(0.0) * 1000.0).round() as u64
}

/// A transcribed span of the source timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    /// Start, in seconds from the beginning of the media.
    pub start: f64,
    /// End, in seconds from the beginning of the media.
    pub end: f64,
    /// Recognized text.
    pub text: String,
    /// Word-level timings, when the recognizer provides them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub words: Vec<Word>,
}

impl Segment {
    /// A segment without word timings.
    pub fn new(start: f64, end: f64, text: impl Into<String>) -> Self {
        Self {
            start,
            end,
            text: text.into(),
            words: Vec::new(),
        }
    }

    /// Number of whitespace-separated words in the text.
    pub fn word_count(&self) -> usize {
        self.text.split_whitespace().count()
    }
}

/// A recognized word.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Word {
    /// Start, in seconds from the beginning of the media.
    pub start: f64,
    /// End, in seconds from the beginning of the media.
    pub end: f64,
    /// The word as recognized.
    pub text: String,
    /// Recognizer confidence between 0 and 1, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f32>,
}

impl Word {
    /// Fit consecutive words into the input range, reserving up to one 10 ms
    /// alignment frame per word near either edge. Times must share a time base.
    pub fn fit<'a>(words: impl IntoIterator<Item = &'a mut Word>, start: f64, end: f64) {
        let words: Vec<_> = words.into_iter().collect();
        if words.is_empty() || end <= start {
            return;
        }
        let count = words.len();
        let frame = 0.010_f64.min((end - start) / count as f64);
        let mut earliest = start;
        for (i, word) in words.into_iter().enumerate() {
            let remaining = count - i;
            word.start = word.start.max(earliest).min(end - remaining as f64 * frame);
            word.end = word
                .end
                .max(word.start + frame)
                .min(end - (remaining - 1) as f64 * frame);
            earliest = word.end;
        }
    }
}
