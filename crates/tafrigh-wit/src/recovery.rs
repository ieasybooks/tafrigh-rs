//! Bounded recovery of explicit unfinished responses. A network, authorization,
//! codec or parse error still fails the request.

use tafrigh::audio::{AudioChunk, SAMPLE_RATE};
use tafrigh::{ChunkRecognizer, Recognition, RecognitionPart, Utterance};

use crate::recognizer::Attempts;
use crate::{WitError, WitRecognizer};

impl WitRecognizer {
    pub(crate) async fn recover(
        &self,
        original: &AudioChunk,
    ) -> Result<Vec<RecognitionPart>, WitError> {
        if !original.start.is_finite()
            || !original.end.is_finite()
            || !original.lead_in.is_finite()
            || original.lead_in < 0.0
            || original.end <= original.start
            || samples(original.lead_in).saturating_add(source_samples(original))
                > original.samples.len()
            || original.audio_duration() > self.max_audio_duration().unwrap_or_default()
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
            let limit = self.attempts() - u32::from(right.is_some());
            match self.send(&current, &mut attempts, limit, true).await {
                Ok(answer) if !answer.utterances.is_empty() || unfinished == 0 => {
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
                        self.wait_to_retry(attempts.counted).await;
                        continue;
                    }
                }
                Err(err) => return Err(err),
            }
            let Some(next) = right.take() else { break };
            current = next;
        }
        if unfinished > 0 {
            tracing::info!(
                chunk = original.index,
                attempts = attempts.counted,
                split,
                unresolved = parts.iter().filter(|p| p.recognition.is_none()).count(),
                "Wit recovery finished"
            );
        }
        Ok(parts)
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
        let mut samples = vec![0; lead];
        samples.extend_from_slice(&chunk.samples[lead + from..lead + to]);
        samples.resize(lead + to - from + (chunk.samples.len() - lead - source), 0);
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
