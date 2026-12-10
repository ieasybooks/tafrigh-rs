use std::path::{Path, PathBuf};

use crate::{Error, Progress, Result, Segment, TranscribeEvent, Transcriber};
use serde::Deserialize;
use tokio::process::Command;

/// Settings for the separately installed `tinyasr-cli` executable.
#[derive(Debug, Clone)]
pub struct TinyAsrOptions {
    /// Executable path or name on PATH.
    pub program: PathBuf,
    /// `FFmpeg` executable used to decode media.
    pub ffmpeg: PathBuf,
    /// Local `TinyASR` model ID.
    pub model: String,
    /// Language code. Defaults to ar for the Arabic model and automatic selection otherwise.
    pub language: Option<String>,
    /// Inference thread count. Zero selects the default of two.
    pub threads: usize,
    /// Inference device. Accepts auto, cpu, gpu, or gpu:N.
    pub device: String,
    /// Directory containing the downloaded models. None uses `./tinyasr-models`.
    pub model_dir: Option<PathBuf>,
}

impl Default for TinyAsrOptions {
    fn default() -> Self {
        Self {
            program: "tinyasr-cli".into(),
            ffmpeg: "ffmpeg".into(),
            model: "ar".into(),
            language: None,
            threads: 2,
            device: "auto".into(),
            model_dir: None,
        }
    }
}

/// A local transcriber that invokes the independent `TinyASR` CLI.
pub struct TinyAsr(TinyAsrOptions);

impl TinyAsr {
    /// Checks that the executable is available before starting a run.
    pub async fn new(mut options: TinyAsrOptions) -> Result<Self> {
        if options.threads > 64 {
            return Err(Error::Source(
                "TinyASR accepts 0 (automatic) or 1–64 threads".into(),
            ));
        }
        if options.threads == 0 {
            options.threads = 2;
        }
        if options.language.is_none() && options.model == "ar" {
            options.language = Some("ar".into());
        }
        let output = Command::new(&options.program)
            .kill_on_drop(true)
            .arg("--version")
            .output()
            .await
            .map_err(|source| Error::ToolUnavailable {
                tool: "tinyasr-cli",
                program: options.program.clone(),
                source,
            })?;
        if !output.status.success() {
            return Err(Error::Source(format!(
                "{} --version failed ({}): {}",
                options.program.display(),
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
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
        let mut command = Command::new(&options.program);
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
        if matches!(options.device.as_str(), "auto" | "cpu") {
            // CPU-only versions of the standalone CLI predate the device flag.
            command.env("TINYASR_DEVICE", &options.device);
        } else {
            command.args(["--device", &options.device]);
        }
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
            .map_err(|source| Error::ToolUnavailable {
                tool: "tinyasr-cli",
                program: options.program.clone(),
                source,
            })?;
        if !output.status.success() {
            return Err(Error::Source(format!(
                "tinyasr-cli failed ({}): {}",
                output.status,
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        for line in String::from_utf8_lossy(&output.stderr).lines() {
            tracing::info!("{line}");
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
