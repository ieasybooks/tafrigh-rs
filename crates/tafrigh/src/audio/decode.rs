use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

use super::SAMPLE_RATE;
use crate::{Error, Result};

/// Maximum time spent waiting for an `ffprobe` duration query.
const FFPROBE_TIMEOUT: Duration = Duration::from_secs(30);

/// Decodes media files to 16 kHz mono signed 16-bit PCM by streaming from `ffmpeg`.
#[derive(Debug, Clone)]
pub struct Decoder {
    ffmpeg: PathBuf,
    ffprobe: PathBuf,
    probe_timeout: Duration,
}

impl Default for Decoder {
    fn default() -> Self {
        Self {
            ffmpeg: "ffmpeg".into(),
            ffprobe: "ffprobe".into(),
            probe_timeout: FFPROBE_TIMEOUT,
        }
    }
}

impl Decoder {
    /// Uses the given `ffmpeg` and `ffprobe` executables instead of the ones on `PATH`.
    pub fn new(ffmpeg: impl Into<PathBuf>, ffprobe: impl Into<PathBuf>) -> Self {
        Self {
            ffmpeg: ffmpeg.into(),
            ffprobe: ffprobe.into(),
            probe_timeout: FFPROBE_TIMEOUT,
        }
    }

    /// Sets the ffprobe deadline for crate-internal tests.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_probe_timeout(mut self, timeout: Duration) -> Self {
        self.probe_timeout = timeout;
        self
    }

    /// Checks that `ffmpeg` can be run, failing with [`Error::ToolUnavailable`] otherwise.
    ///
    /// `ffprobe` is optional (it only provides durations for progress percentages) and is not
    /// checked.
    pub async fn check(&self) -> Result<()> {
        let status = tokio::process::Command::new(&self.ffmpeg)
            .arg("-version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .status()
            .await;
        Error::check_tool("ffmpeg", &self.ffmpeg, "-version", status)
    }

    /// Starts decoding `path`. Samples are read incrementally from the returned reader.
    ///
    /// Fails with [`Error::ToolUnavailable`] when `ffmpeg` cannot be started.
    pub fn open(&self, path: &Path) -> Result<PcmReader> {
        let mut child = Command::new(&self.ffmpeg)
            .args([
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-xerror",
                "-i",
            ])
            .arg(path)
            .args(["-vn", "-sn", "-dn", "-ac", "1", "-ar"])
            .arg(SAMPLE_RATE.to_string())
            .args(["-f", "s16le", "-acodec", "pcm_s16le", "-"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|err| Error::tool("ffmpeg", &self.ffmpeg, err))?;

        let stdout = child.stdout.take().expect("stdout is piped");
        let mut stderr = child.stderr.take().expect("stderr is piped");
        let stderr = std::thread::spawn(move || {
            const TAIL: usize = 8192;
            let mut tail = Vec::with_capacity(2 * TAIL);
            let mut block = [0; TAIL];
            loop {
                match stderr.read(&mut block) {
                    Ok(0) => break,
                    Ok(n) => {
                        tail.extend_from_slice(&block[..n]);
                        tail.drain(..tail.len().saturating_sub(TAIL));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                    Err(_) => break,
                }
            }
            String::from_utf8_lossy(&tail).into_owned()
        });

        Ok(PcmReader {
            path: path.to_owned(),
            child: Arc::new(Mutex::new(child)),
            stdout,
            stderr: Some(stderr),
            carry: None,
            bytes: Vec::new(),
            finished: false,
        })
    }

    /// Container duration in seconds, if `ffprobe` is available, answers in time and the file
    /// reports one.
    pub async fn probe_duration(&self, path: &Path) -> Option<f64> {
        let output = tokio::process::Command::new(&self.ffprobe)
            .args(["-v", "error", "-show_entries", "format=duration"])
            .args(["-of", "default=noprint_wrappers=1:nokey=1"])
            .arg(path)
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .output();
        let output = tokio::time::timeout(self.probe_timeout, output)
            .await
            .ok()?
            .ok()?;
        if !output.status.success() {
            return None;
        }
        String::from_utf8_lossy(&output.stdout)
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
    }
}

/// Streaming PCM reader over a running `ffmpeg` process. Kills the process when dropped early.
///
/// Reading is blocking; use it from a blocking thread.
pub struct PcmReader {
    path: PathBuf,
    child: Arc<Mutex<Child>>,
    stdout: ChildStdout,
    stderr: Option<JoinHandle<String>>,
    carry: Option<u8>,
    bytes: Vec<u8>,
    finished: bool,
}

/// Lets the consumer interrupt a blocked pipe read. The reader reaps the child.
pub(crate) struct DecoderGuard(Weak<Mutex<Child>>);

impl Drop for DecoderGuard {
    fn drop(&mut self) {
        if let Some(child) = self.0.upgrade() {
            let _ = child
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .kill();
        }
    }
}

impl PcmReader {
    pub(crate) fn guard(&self) -> DecoderGuard {
        DecoderGuard(Arc::downgrade(&self.child))
    }

    fn child(&self) -> std::sync::MutexGuard<'_, Child> {
        self.child
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Reads up to `max` samples into `out` (cleared first). Returns `Ok(0)` at end of stream.
    pub fn read(&mut self, out: &mut Vec<i16>, max: usize) -> Result<usize> {
        out.clear();
        if self.finished {
            return Ok(0);
        }
        let want = max.max(1) * 2;
        self.bytes.resize(want, 0);
        loop {
            let mut filled = 0;
            if let Some(byte) = self.carry.take() {
                self.bytes[0] = byte;
                filled = 1;
            }
            let read = self.stdout.read(&mut self.bytes[filled..]).map_err(|err| {
                Error::io(format!("reading audio of {}", self.path.display()), err)
            })?;
            filled += read;
            if read == 0 {
                self.finish_process()?;
                return Ok(0);
            }
            let whole = filled / 2 * 2;
            if filled > whole {
                self.carry = Some(self.bytes[whole]);
            }
            out.extend(
                self.bytes[..whole]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&pair| i16::from_le_bytes(pair)),
            );
            if !out.is_empty() {
                return Ok(out.len());
            }
        }
    }

    fn finish_process(&mut self) -> Result<()> {
        // A decoder may close stdout before exiting. Keep the child accessible
        // to the guard while waiting, even if both pipes have already closed.
        let status = loop {
            if let Some(status) = self
                .child()
                .try_wait()
                .map_err(|err| Error::io("waiting for ffmpeg", err))?
            {
                break status;
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        self.finished = true;
        let stderr = self
            .stderr
            .take()
            .and_then(|handle| handle.join().ok())
            .unwrap_or_default();
        // With -xerror FFmpeg 6 can stop mid-file, print a decode error and
        // still exit successfully. Only error-level diagnostics are enabled.
        if status.success() && stderr.trim().is_empty() {
            return Ok(());
        }
        if status.code().is_none() {
            return Err(Error::io(
                "ffmpeg was interrupted",
                std::io::Error::other(status.to_string()),
            ));
        }
        let message = stderr
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .map_or("ffmpeg failed", str::trim)
            .to_owned();
        Err(Error::Decode {
            path: self.path.clone(),
            message: format!("{message} ({status})"),
        })
    }
}

impl Drop for PcmReader {
    fn drop(&mut self) {
        if !self.finished {
            let _ = self.child().kill();
            let _ = self.child().wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::ErrorKind;

    use super::*;

    fn kind(result: Result<impl Sized>) -> Option<ErrorKind> {
        match result {
            Err(Error::ToolUnavailable {
                tool: "ffmpeg",
                source,
                ..
            }) => Some(source.kind()),
            _ => None,
        }
    }

    #[test]
    fn damaged_pcm_does_not_succeed_with_a_partial_recording() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("bad.wav");
        let mut wav = crate::audio::AudioChunk {
            index: 0,
            start: 0.,
            end: 3.,
            lead_in: 0.,
            samples: vec![0; 48000],
        }
        .wav_bytes();
        wav.truncate(32045);
        std::fs::write(&file, wav).unwrap();
        let mut reader = Decoder::default().open(&file).unwrap();
        let mut samples = Vec::new();
        loop {
            match reader.read(&mut samples, 4096) {
                Ok(0) => panic!("decoder accepted a damaged recording"),
                Err(Error::Decode { .. }) => break,
                Err(error) => panic!("{error}"),
                Ok(_) => {}
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn partial_pcm_and_an_error_are_not_success_even_with_exit_code_zero() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("decoder");
        std::fs::write(
            &script,
            "#!/bin/sh\nprintf '\\001\\000'\necho 'bad frame' >&2\nexit 0\n",
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let mut reader = Decoder::new(script, "false")
            .open(Path::new("test.mp3"))
            .unwrap();
        let mut samples = Vec::new();
        assert_eq!(reader.read(&mut samples, 16).unwrap(), 1);
        assert!(
            matches!(reader.read(&mut samples, 16), Err(Error::Decode { message, .. }) if message.contains("bad frame"))
        );
    }

    #[tokio::test]
    async fn missing_or_broken_ffmpeg_is_unavailable() {
        let missing = Decoder::new("/nonexistent/ffmpeg", "/nonexistent/ffprobe");
        assert_eq!(kind(missing.check().await), Some(ErrorKind::NotFound));
        assert_eq!(
            kind(missing.open(Path::new("a.mp3"))),
            Some(ErrorKind::NotFound)
        );
        assert_eq!(missing.probe_duration(Path::new("a.mp3")).await, None);

        #[cfg(unix)]
        {
            let broken = Decoder::new("false", "false");
            assert_eq!(kind(broken.check().await), Some(ErrorKind::Other));
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn probe_timeout_returns_without_waiting_for_ffprobe() {
        use std::os::unix::fs::PermissionsExt;

        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("ffprobe.sh");
        std::fs::write(&path, b"#!/bin/sh\nexec sleep 10\n").unwrap();
        let mut permissions = std::fs::metadata(&path).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&path, permissions).unwrap();

        let decoder = Decoder::new("true", &path).with_probe_timeout(Duration::from_millis(200));
        let started = std::time::Instant::now();
        assert_eq!(decoder.probe_duration(Path::new("audio.mp3")).await, None);
        assert!(started.elapsed() < Duration::from_secs(2));
    }
}
