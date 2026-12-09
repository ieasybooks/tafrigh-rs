use std::path::Path;

use serde::Deserialize;
use tafrigh::{Error, Progress, Result, Segment, TranscribeEvent, Transcriber, Word};
use tokio::process::Command;

pub struct TinyAsr {
    threads: String,
}

impl TinyAsr {
    pub async fn new(threads: usize) -> anyhow::Result<Self> {
        let output = Command::new("tinyasr")
            .kill_on_drop(true)
            .arg("--help")
            .output()
            .await
            .map_err(|err| {
                anyhow::anyhow!(
                    "could not run tinyasr; install tinyasr==0.1.0 and add it to PATH: {err}"
                )
            })?;
        anyhow::ensure!(output.status.success(), "tinyasr --help failed");
        Ok(Self {
            threads: threads.to_string(),
        })
    }
}

#[derive(Deserialize)]
struct Transcript {
    pieces: Vec<Piece>,
}

#[derive(Deserialize)]
struct Piece {
    words: Vec<TimedWord>,
}

#[derive(Deserialize)]
struct TimedWord {
    #[serde(flatten)]
    word: Word,
    join: bool,
}

#[async_trait::async_trait]
impl Transcriber for TinyAsr {
    async fn transcribe(
        &self,
        media: &Path,
        progress: &dyn Progress<TranscribeEvent>,
    ) -> Result<Vec<Segment>> {
        progress.report(TranscribeEvent::Started { duration: None });
        let output = Command::new("tinyasr")
            .kill_on_drop(true)
            .args([
                "transcribe",
                "--model",
                "ar",
                "--language",
                "ar",
                "--json",
                "--threads",
                &self.threads,
                "--",
            ])
            .arg(media)
            .output()
            .await
            .map_err(|err| Error::io("could not run tinyasr", err))?;
        if !output.status.success() {
            return Err(Error::Source(format!(
                "TinyASR failed ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        segments(&output.stdout)
    }
}

fn segments(json: &[u8]) -> Result<Vec<Segment>> {
    let transcript: Transcript =
        serde_json::from_slice(json).map_err(|err| Error::parse("invalid TinyASR JSON", err))?;
    let mut segments: Vec<Segment> = Vec::new();
    for piece in transcript.pieces {
        for TimedWord { word, join } in piece.words {
            if let Some(segment) = segments.last_mut().filter(|_| join) {
                segment.text.push_str(&word.text);
                segment.end = segment.end.max(word.end);
                if let Some(previous) = segment.words.last_mut() {
                    previous.text.push_str(&word.text);
                    previous.end = segment.end;
                }
            } else {
                segments.push(Segment {
                    start: word.start,
                    end: word.end,
                    text: word.text.clone(),
                    words: vec![word],
                });
            }
        }
    }
    Ok(segments)
}

#[cfg(test)]
mod tests {
    use super::segments;

    #[test]
    fn keeps_model_times_and_attached_punctuation() {
        let result = segments(
            br#"{"pieces":[{"words":[
            {"text":"word","start":0.4,"end":0.8,"join":false},
            {"text":".","start":0.8,"end":0.9,"join":true},
            {"text":"next","start":1.1,"end":1.3,"join":false}
        ]}]}"#,
        )
        .unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].text, "word.");
        assert_eq!(result[0].words.len(), 1);
        assert_eq!(result[0].words[0].text, "word.");
        assert_eq!(result[0].words[0].end.to_bits(), 0.9_f64.to_bits());
        assert_eq!(result[0].start.to_bits(), 0.4_f64.to_bits());
        assert_eq!(result[0].end.to_bits(), 0.9_f64.to_bits());
        assert_eq!(result[1].words[0].start.to_bits(), 1.1_f64.to_bits());
    }
}
