//! Bounded recovery of explicit unfinished responses. A network, authorization,
//! codec or parse error still fails the request.

use tafrigh::audio::{AudioChunk, SAMPLE_RATE};
use tafrigh::{ChunkRecognition, Recognition, RecognitionPart, Utterance};

use super::{Attempts, StreamMode};
use crate::{WitError, WitRecognizer};

impl WitRecognizer {
    pub(super) async fn recover(
        &self,
        original: &AudioChunk,
    ) -> Result<ChunkRecognition, WitError> {
        if !original.start.is_finite()
            || !original.end.is_finite()
            || !original.lead_in.is_finite()
            || original.lead_in < 0.0
            || original.start < 0.0
            || source_samples(original) == 0
            || samples(original.lead_in).saturating_add(source_samples(original))
                > original.samples.len()
            || original.audio_duration() > self.config.audio_limit()
        {
            return Err(WitError::Config("invalid recovery chunk bounds".into()));
        }
        let mut attempts = Attempts::default();
        let mut unfinished = 0;
        let mut parts = Vec::new();
        let mut current = original.clone();
        let mut right = None;
        let mut split = false;

        loop {
            // Reserve an attempt for the other half. Do not give either half its
            // own fresh retry budget, even when the first request was throttled.
            let limit = self.config.max_attempts - u32::from(right.is_some());
            let mode = if unfinished == 0 {
                StreamMode::Recover
            } else {
                StreamMode::RetryWav
            };
            match self.send(&current, &mut attempts, limit, mode).await {
                Ok(answer) if unfinished == 0 => return Ok(ChunkRecognition::Complete(answer)),
                Ok(answer) if !answer.utterances.is_empty() => {
                    parts.push(RecognitionPart::complete(&current, answer));
                }
                Ok(_) => {
                    // An empty answer after a partial cannot confirm what was said.
                    parts.push(missing(&current));
                }
                Err(WitError::Unfinished(details)) => {
                    unfinished += 1;
                    let remaining = limit - attempts.counted;
                    if let Some(cut) = prefix_end(&current, &details.confirmed) {
                        let (prefix, tail) = divide(&current, cut);
                        let utterances = details
                            .confirmed
                            .into_iter()
                            .map(|u| self.normalize(u))
                            .collect();
                        parts.push(RecognitionPart::complete(
                            &prefix,
                            Recognition { utterances },
                        ));
                        current = tail;
                    } else if !split
                        && remaining >= 2
                        && unfinished >= 2
                        && current.end - current.start >= 2.0
                    {
                        // One bisection after the full WAV retry. Keep at least a
                        // second of context on each side of the cut.
                        let (left, rest) = divide(&current, source_samples(&current) / 2);
                        current = left;
                        right = Some(rest);
                        split = true;
                    }
                    if remaining == 0 {
                        parts.push(missing(&current));
                    } else {
                        self.wait_to_retry(original.index, attempts.counted, "unfinished stream")
                            .await;
                        continue;
                    }
                }
                Err(err) => return Err(err),
            }
            let Some(next) = right.take() else { break };
            current = next;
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

fn missing(chunk: &AudioChunk) -> RecognitionPart {
    RecognitionPart {
        start: chunk.start,
        end: chunk.end,
        lead_in: chunk.lead_in,
        recognition: None,
    }
}

fn samples(seconds: f64) -> usize {
    (seconds * f64::from(SAMPLE_RATE)).round() as usize
}

fn source_samples(chunk: &AudioChunk) -> usize {
    samples(chunk.end - chunk.start)
}

/// Only trust a boundary backed by ordered, timed final words. Without it
/// retry the entire request rather than guessing where speech continues.
fn prefix_end(chunk: &AudioChunk, confirmed: &[Utterance]) -> Option<usize> {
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
            {
                return None;
            }
            end = word.end;
        }
    }
    let cut = samples(end - chunk.lead_in);
    (cut > 0 && cut < source_samples(chunk)).then_some(cut)
}

fn divide(chunk: &AudioChunk, cut: usize) -> (AudioChunk, AudioChunk) {
    let lead = samples(chunk.lead_in);
    let source = source_samples(chunk);
    let middle = chunk.start + cut as f64 / f64::from(SAMPLE_RATE);
    let part = |start, end, from, to| {
        let mut samples = chunk.samples[..lead].to_vec();
        samples.extend_from_slice(&chunk.samples[lead + from..lead + to]);
        samples.extend_from_slice(&chunk.samples[lead + source..]);
        AudioChunk {
            index: chunk.index,
            start,
            end,
            lead_in: chunk.lead_in,
            samples,
        }
    };
    (
        part(chunk.start, middle, 0, cut),
        part(middle, chunk.end, cut, source),
    )
}
