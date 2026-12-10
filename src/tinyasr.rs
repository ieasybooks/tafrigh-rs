use std::path::Path;

use anyhow::Context;
use serde::Deserialize;
use tafrigh::{Error, Progress, Result, Segment, TranscribeEvent, Transcriber};
use tokio::process::Command;

use crate::setup::TinyAsrRun;

pub struct TinyAsr(TinyAsrRun);

impl TinyAsr {
    pub async fn new(options: TinyAsrRun) -> anyhow::Result<Self> {
        let output = Command::new("tinyasr-cli")
            .kill_on_drop(true)
            .arg("--version")
            .output()
            .await
            .context("could not run tinyasr-cli; install it separately and add it to PATH")?;
        anyhow::ensure!(output.status.success(), "tinyasr-cli --version failed");
        Ok(Self(options))
    }
}

#[derive(Deserialize)]
struct Transcript {
    schema_version: u32,
    segments: Vec<Segment>,
}

#[async_trait::async_trait]
impl Transcriber for TinyAsr {
    async fn transcribe(
        &self,
        media: &Path,
        progress: &dyn Progress<TranscribeEvent>,
    ) -> Result<Vec<Segment>> {
        progress.report(TranscribeEvent::Started { duration: None });
        let options = &self.0;
        let mut command = Command::new("tinyasr-cli");
        command.kill_on_drop(true).args([
            "transcribe",
            "--model",
            &options.model,
            "--threads",
            &options.threads.to_string(),
            "--format",
            "json",
        ]);
        command.arg("--ffmpeg").arg(&options.ffmpeg);
        if let Some(language) = &options.language {
            command.args(["--language", language]);
        }
        if let Some(directory) = &options.model_dir {
            command.arg("--model-dir").arg(directory);
        }
        let output = command
            .arg("--")
            .arg(media)
            .output()
            .await
            .map_err(|err| Error::io("could not run tinyasr-cli", err))?;
        if !output.status.success() {
            return Err(Error::Source(format!(
                "tinyasr-cli failed ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        let transcript: Transcript = serde_json::from_slice(&output.stdout)
            .map_err(|err| Error::parse("invalid tinyasr-cli JSON", err))?;
        if transcript.schema_version != 1 {
            return Err(Error::Source(format!(
                "unsupported tinyasr-cli schema version {}",
                transcript.schema_version
            )));
        }
        Ok(transcript.segments)
    }
}
