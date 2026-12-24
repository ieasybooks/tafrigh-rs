//! Bounded recovery of explicit unfinished responses. Other errors remain fatal.

use std::borrow::Cow;

use tafrigh::audio::{AudioChunk, SAMPLE_RATE};
use tafrigh::{ChunkRecognition, Recognition, RecognitionPart, Utterance};

use super::{Attempts, StreamMode};
use crate::{WitError, WitRecognizer};

impl WitRecognizer {
    pub(super) async fn recover(
        &self,
        original: &AudioChunk,
    ) -> Result<ChunkRecognition, WitError> {
        if original.audio_duration() > self.config.audio_limit() {
            return Err(WitError::Config(
                "recovery chunk exceeds Wit audio limit".into(),
            ));
        }
        let mut pending = vec![Piece::new(original)?];
        let mut attempts = Attempts::default();
        let mut unfinished = 0;
        let mut parts = Vec::new();
        let mut split = false;

        while let Some(mut piece) = pending.pop() {
            // Reserve an attempt for the right side of a split.
            let limit = self.config.max_attempts - u32::from(!pending.is_empty());
            let mode = if unfinished == 0 {
                StreamMode::Recover
            } else {
                StreamMode::RetryWav
            };
            match self.send(&piece.audio(), &mut attempts, limit, mode).await {
                Ok(answer) if unfinished == 0 => return Ok(ChunkRecognition::Complete(answer)),
                Ok(answer) => {
                    let confirmed = !answer.utterances.is_empty() || piece.silence_possible;
                    parts.push(piece.part(confirmed.then_some(answer)));
                }
                Err(WitError::Unfinished(details)) => {
                    unfinished += 1;
                    let remaining = limit - attempts.counted;
                    let cut = piece.prefix_end(&details.confirmed);
                    // A completed silent retry can settle an empty partial. Never
                    // erase evidence of speech on this piece or either child.
                    piece.silence_possible &=
                        details.empty_tail && (details.confirmed.is_empty() || cut.is_some());
                    let next = if let Some(cut) = cut {
                        let utterances = details
                            .confirmed
                            .into_iter()
                            .map(|u| self.normalize(u))
                            .collect();
                        let (prefix, tail) = piece.divide(cut);
                        parts.push(prefix.part(Some(Recognition { utterances })));
                        if tail.len() == 0 {
                            continue;
                        }
                        tail
                    } else if !split && remaining >= 2 && unfinished >= 2 && piece.len() >= 2 * RATE
                    {
                        let (left, right) = piece.divide(piece.quiet_cut());
                        pending.push(right);
                        split = true;
                        left
                    } else {
                        piece
                    };
                    if remaining == 0 {
                        parts.push(next.part(None));
                    } else {
                        self.wait_to_retry(original.index, attempts.counted, "unfinished stream")
                            .await;
                        pending.push(next);
                    }
                }
                Err(err) => return Err(err),
            }
        }
        tracing::info!(
            chunk = original.index,
            attempts = attempts.counted,
            split,
            unresolved = parts.iter().filter(|p| p.recognition.is_none()).count(),
            "Wit recovery finished"
        );
        Ok(ChunkRecognition::Recovered(parts))
    }
}

const RATE: usize = SAMPLE_RATE as usize;

fn samples(seconds: f64) -> usize {
    (seconds * f64::from(SAMPLE_RATE)).round() as usize
}

// All cuts are integer offsets into the same original PCM. Reconstructing a
// child's length from its rounded timestamps can put a slice one sample past EOF.
#[derive(Clone, Copy)]
struct Piece<'a> {
    original: &'a AudioChunk,
    lead: usize,
    source: usize,
    from: usize,
    to: usize,
    silence_possible: bool,
}

impl<'a> Piece<'a> {
    fn new(original: &'a AudioChunk) -> Result<Self, WitError> {
        let lead = samples(original.lead_in);
        let source = samples(original.end - original.start);
        if !original.start.is_finite()
            || !original.end.is_finite()
            || !original.lead_in.is_finite()
            || original.lead_in < 0.0
            || original.start < 0.0
            || source == 0
            || lead.saturating_add(source) > original.samples.len()
        {
            return Err(WitError::Config("invalid recovery chunk bounds".into()));
        }
        Ok(Self {
            original,
            lead,
            source,
            from: 0,
            to: source,
            silence_possible: true,
        })
    }

    fn len(self) -> usize {
        self.to - self.from
    }

    fn time(self, offset: usize) -> f64 {
        if offset == self.source {
            self.original.end
        } else {
            self.original.start + offset as f64 / f64::from(SAMPLE_RATE)
        }
    }

    fn part(self, recognition: Option<Recognition>) -> RecognitionPart {
        RecognitionPart {
            start: self.time(self.from),
            end: self.time(self.to),
            lead_in: self.original.lead_in,
            recognition,
        }
    }

    fn audio(self) -> Cow<'a, AudioChunk> {
        if self.len() == self.source {
            return Cow::Borrowed(self.original);
        }
        let original = &self.original.samples;
        let mut samples = Vec::with_capacity(original.len() - self.source + self.len());
        samples.extend_from_slice(&original[..self.lead]);
        samples.extend_from_slice(&original[self.lead + self.from..self.lead + self.to]);
        samples.extend_from_slice(&original[self.lead + self.source..]);
        Cow::Owned(AudioChunk {
            index: self.original.index,
            start: self.time(self.from),
            end: self.time(self.to),
            lead_in: self.original.lead_in,
            samples,
        })
    }

    fn divide(self, cut: usize) -> (Self, Self) {
        let middle = self.from + cut;
        (
            Self { to: middle, ..self },
            Self {
                from: middle,
                ..self
            },
        )
    }

    fn prefix_end(self, confirmed: &[Utterance]) -> Option<usize> {
        let mut end = 0.0;
        for utterance in confirmed {
            if utterance.words.is_empty() {
                return None;
            }
            for word in &utterance.words {
                if !word.start.is_finite()
                    || !word.end.is_finite()
                    || word.start < end
                    || word.end <= word.start
                    || samples(word.start) >= self.lead + self.len()
                    || samples(word.end) <= self.lead
                {
                    return None;
                }
                end = word.end;
            }
        }
        let cut = samples(end).checked_sub(self.lead)?;
        let padded_len = self.original.samples.len() - self.source + self.len();
        // A final word can run into the trailing pad. No source audio remains
        // to retry in that case, even if the stream ends with a partial.
        (cut > 0 && samples(end) <= padded_len).then_some(cut.min(self.len()))
    }

    // Prefer the quietest 20 ms window near the middle, leaving at least a
    // second of context on each side. Equal energy favors the midpoint.
    fn quiet_cut(self) -> usize {
        let margin = RATE.max(self.len() / 4);
        let middle = self.len() / 2;
        let radius = RATE / 100;
        let samples = &self.original.samples[self.lead + self.from..self.lead + self.to];
        (margin..=self.len() - margin)
            .step_by(radius)
            .chain(std::iter::once(middle))
            .min_by_key(|&cut| {
                let energy = samples[cut - radius..cut + radius]
                    .iter()
                    .map(|&sample| i64::from(sample).pow(2))
                    .sum::<i64>();
                (energy, cut.abs_diff(middle))
            })
            .unwrap_or(middle)
    }
}
