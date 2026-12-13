use std::collections::HashSet;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, PoisonError};

use serde_json::Value;
use tokio::process::Command;

use super::{Media, MediaItem};
use crate::{Error, Result};
use sha2::{Digest, Sha256};

struct DownloadCache(PathBuf);

impl DownloadCache {
    fn new(dir: &Path, url: &str, args: &[String]) -> Self {
        let key = Sha256::digest(serde_json::to_vec(&(url, args)).expect("string array"));
        let mut name = String::from(".tafrigh-");
        for byte in key {
            write!(name, "{byte:02x}").expect("string");
        }
        name.push_str(".download");
        Self(dir.join(name))
    }

    async fn lookup(&self) -> Option<PathBuf> {
        let bytes = tokio::fs::read(&self.0).await.ok()?;
        let (path, expected): (PathBuf, [u8; 32]) = serde_json::from_slice(&bytes).ok()?;
        let path = path.canonicalize().ok()?;
        let root = self.0.parent()?.canonicalize().ok()?;
        if !path.starts_with(root) || !path.is_file() {
            return None;
        }
        (audio_hash(&path).await.ok()? == expected).then_some(path)
    }

    async fn record(&self, path: &Path) {
        let store = async {
            let digest = audio_hash(path).await?;
            let mut file =
                tempfile::NamedTempFile::new_in(self.0.parent().expect("cache directory"))?;
            serde_json::to_writer(&mut file, &(path.canonicalize()?, digest))?;
            file.persist(&self.0)?;
            Ok::<_, std::io::Error>(())
        };
        if let Err(error) = store.await {
            tracing::warn!(%error, "could not cache downloaded audio");
        }
    }
}

async fn audio_hash(path: &Path) -> std::io::Result<[u8; 32]> {
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || {
        let mut hash = Sha256::new();
        let mut input = BufReader::new(std::fs::File::open(path)?);
        loop {
            let buf = input.fill_buf()?;
            if buf.is_empty() {
                break;
            }
            hash.update(buf);
            let n = buf.len();
            input.consume(n);
        }
        Ok(hash.finalize().into())
    })
    .await?
}

fn publish_download(source: &Path, target: &Path) -> Result<PathBuf> {
    publish_with(source, target, |from, to| {
        // Prefer a no-replace move. The staging directory owns cleanup on failure.
        let mut file = tempfile::TempPath::try_from_path(from)?;
        file.disable_cleanup(true);
        file.persist_noclobber(to).map_err(|e| e.error)
    })
}

fn publish_with(
    source: &Path,
    target: &Path,
    publish: impl Fn(&Path, &Path) -> std::io::Result<()>,
) -> Result<PathBuf> {
    let error = |e| Error::io(format!("saving {}", target.display()), e);
    std::fs::create_dir_all(target.parent().expect("download directory")).map_err(error)?;
    let mut path = target.to_owned();
    for suffix in 2.. {
        let result = publish(source, &path).or_else(|e| match e.kind() {
            // Some filesystems reject both no-replace moves and hard links.
            // Linux can report EPERM for a filesystem without link support.
            std::io::ErrorKind::Unsupported
            | std::io::ErrorKind::PermissionDenied
            | std::io::ErrorKind::CrossesDevices => copy_new(std::fs::File::open(source)?, &path),
            _ => Err(e),
        });
        match result {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let mut stem = target.file_stem().unwrap_or_default().to_owned();
                stem.push(format!("-{suffix}"));
                if let Some(ext) = target.extension() {
                    stem.push(".");
                    stem.push(ext);
                }
                path = target.with_file_name(stem);
            }
            Err(e) => return Err(error(e)),
        }
    }
    unreachable!()
}

fn copy_new(mut source: impl std::io::Read, path: &Path) -> std::io::Result<()> {
    let mut output = std::fs::File::create_new(path)?;
    let result = std::io::copy(&mut source, &mut output).and_then(|_| output.sync_all());
    if result.is_err() {
        drop(output);
        let _ = std::fs::remove_file(path);
    }
    result
}

/// Resolves and downloads URLs with the `yt-dlp` executable.
///
/// Playlists and channels are resolved flat (fast, no per-video requests); each item is then
/// downloaded right before it is transcribed, and reused if already present.
///
/// yt-dlp's warnings (e.g. that no JS runtime was found) are logged through `tracing`, each
/// distinct one once.
#[derive(Debug, Clone)]
pub struct YtDlp {
    program: PathBuf,
    args: Vec<String>,
    download_dir: PathBuf,
    save_metadata: bool,
    /// Messages already logged; shared between clones.
    logged: Arc<Mutex<HashSet<String>>>,
}

impl YtDlp {
    /// Downloads into `download_dir`, using `yt-dlp` from `PATH`.
    pub fn new(download_dir: impl Into<PathBuf>) -> Self {
        Self {
            program: "yt-dlp".into(),
            args: Vec::new(),
            download_dir: download_dir.into(),
            save_metadata: false,
            logged: Arc::default(),
        }
    }

    /// Path to the yt-dlp executable.
    #[must_use]
    pub fn program(mut self, program: impl Into<PathBuf>) -> Self {
        self.program = program.into();
        self
    }

    /// Extra yt-dlp arguments. Audio downloads allow overrides; backends may enforce
    /// their required arguments after these.
    #[must_use]
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.args = args.into_iter().map(Into::into).collect();
        self
    }

    /// Writes yt-dlp's JSON for each resolved URL to `<download dir>/.tafrigh-metadata/<id>.info.json`.
    #[must_use]
    pub fn save_metadata(mut self, save: bool) -> Self {
        self.save_metadata = save;
        self
    }

    /// Where downloads go.
    pub fn download_dir(&self) -> &Path {
        &self.download_dir
    }

    /// Checks that yt-dlp can be run, failing with [`Error::ToolUnavailable`] otherwise.
    pub async fn check(&self) -> Result<()> {
        let status = Command::new(&self.program)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .status()
            .await;
        Error::check_tool("yt-dlp", &self.program, "--version", status)
    }

    /// Lists the downloadable items behind `url`.
    pub async fn resolve(&self, url: &str) -> Result<Vec<MediaItem>> {
        let command = self.with_defaults(
            &["--flat-playlist", "--dump-single-json", "--ignore-errors"],
            url,
        );
        self.list_output(command, url).await
    }

    /// Runs yt-dlp with the configured extra arguments followed by `args`, and returns its
    /// standard output. `args` come last, so backends can enforce the options they rely on;
    /// include `--` and the URL when the run needs one. `url` names the item in errors.
    pub async fn run<I, S>(&self, args: I, url: &str) -> Result<Vec<u8>>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        self.output(self.enforcing(args), url).await?.complete()
    }

    /// Lists the items behind `url` from a run with `args`, which must include
    /// `--dump-single-json`. Like [`Self::resolve`], it skips unavailable entries, saves the
    /// metadata when enabled, and accepts a failed run that still printed JSON, such as a
    /// playlist with unavailable entries.
    pub async fn list<I, S>(&self, args: I, url: &str) -> Result<Vec<MediaItem>>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        self.list_output(self.enforcing(args), url).await
    }

    async fn list_output(&self, command: Command, url: &str) -> Result<Vec<MediaItem>> {
        let output = self.output(command, url).await?;
        let items = self.items(url, &output.bytes).await;
        if items.as_ref().is_ok_and(|list| !list.is_empty()) {
            if let Some(error) = output.error {
                self.log_once(&error.to_string());
            }
        } else if let Some(error) = output.error {
            return Err(error);
        }
        items
    }

    /// Parses yt-dlp JSON metadata into items and saves it when metadata output is enabled.
    async fn items(&self, url: &str, output: &[u8]) -> Result<Vec<MediaItem>> {
        let info: Value = serde_json::from_slice(output)
            .map_err(|err| Error::parse(format!("yt-dlp returned invalid JSON for {url}"), err))?;

        if !info.is_object() {
            return Err(Error::Source(format!(
                "yt-dlp returned no metadata for {url}"
            )));
        }
        if self.save_metadata {
            let id = info
                .get("id")
                .and_then(Value::as_str)
                .map_or_else(|| "metadata".to_owned(), sanitize);
            let directory = self.download_dir.join(".tafrigh-metadata");
            tokio::fs::create_dir_all(&directory)
                .await
                .map_err(|e| Error::io(format!("creating {}", directory.display()), e))?;
            let path = directory.join(format!("{id}.info.json"));
            crate::output::write_atomic(&path, |sink| {
                Ok(serde_json::to_writer_pretty(sink, &info)?)
            })?;
        }

        let mut entries = Vec::new();
        flatten(&info, &mut entries);
        let mut seen = HashSet::new();
        let mut items = Vec::new();
        for entry in entries {
            let Some(id) = entry.get("id").and_then(Value::as_str) else {
                continue;
            };
            let title = entry.get("title").and_then(Value::as_str);
            if let Some(reason) = unavailable(entry) {
                tracing::info!("skipping {id} ({}): {reason}", title.unwrap_or("untitled"));
                continue;
            }
            let Some(link) = ["webpage_url", "url", "original_url"]
                .iter()
                .find_map(|key| entry.get(*key).and_then(Value::as_str))
            else {
                continue;
            };
            let extractor = entry
                .get("extractor_key")
                .or_else(|| entry.get("extractor"))
                .and_then(Value::as_str);
            if !seen.insert((extractor, id, link)) {
                continue;
            }
            let id = sanitize(id);
            items.push(MediaItem {
                id: Arc::from(id.as_str()),
                title: title.map(Arc::from),
                media: Media::Remote {
                    url: link.to_owned(),
                },
                link: Some(link.to_owned()),
            });
        }
        Ok(items)
    }

    /// Downloads the audio of `item` (or reuses an earlier download) and returns its path.
    pub async fn download(&self, item: &MediaItem) -> Result<PathBuf> {
        let url = match &item.media {
            Media::File(path) => return Ok(path.clone()),
            Media::Remote { url } => url,
        };

        tokio::fs::create_dir_all(&self.download_dir)
            .await
            .map_err(|err| Error::io(format!("creating {}", self.download_dir.display()), err))?;
        let cache = DownloadCache::new(&self.download_dir, url, &self.args);
        if let Some(path) = cache.lookup().await {
            return Ok(path);
        }
        // yt-dlp itself reuses files by name. Give it an empty directory on cache misses.
        let staging = tempfile::tempdir_in(&self.download_dir)
            .map_err(|e| Error::io("staging audio download", e))?;
        let template = format!(
            "{}/%(id)s.%(ext)s",
            staging.path().to_string_lossy().replace('%', "%%")
        );
        let command = self.with_defaults(
            &[
                "-f",
                "bestaudio/best",
                "--no-playlist",
                "--no-simulate",
                "--no-progress",
                "--print",
                "after_move:filepath",
                "-o",
                template.as_ref(),
            ],
            url,
        );
        let output = self.output(command, url).await?.complete()?;
        let stdout = String::from_utf8_lossy(&output);
        let path = stdout
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| !line.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.is_file())
            .ok_or_else(|| Error::Source(format!("yt-dlp did not produce a file for {url}")))?;
        let relative = path
            .canonicalize()
            .and_then(|p| {
                Ok(p.strip_prefix(staging.path().canonicalize()?)
                    .ok()
                    .map(Path::to_owned))
            })
            .map_err(|e| Error::io("locating downloaded audio", e))?;
        let Some(relative) = relative else {
            // Explicit yt-dlp output templates own their own placement and caching.
            return Ok(path);
        };
        let target = self.download_dir.join(relative);
        let destination = crate::error::task_result(
            tokio::task::spawn_blocking(move || {
                // Keep the staged source alive even if the caller cancels a large copy.
                let _staging = staging;
                publish_download(&path, &target)
            })
            .await,
        )?;
        cache.record(&destination).await;
        Ok(destination)
    }

    /// yt-dlp on `url` with `defaults` that the configured extra arguments may override.
    fn with_defaults(&self, defaults: &[&str], url: &str) -> Command {
        let mut command = Command::new(&self.program);
        command.args(defaults).args(&self.args).arg("--").arg(url);
        command
    }

    /// yt-dlp with the configured extra arguments, then `args`, which take precedence.
    fn enforcing<S: AsRef<OsStr>>(&self, args: impl IntoIterator<Item = S>) -> Command {
        let mut command = Command::new(&self.program);
        command.args(&self.args).args(args);
        command
    }

    async fn output(&self, mut command: Command, url: &str) -> Result<DownloadOutput> {
        let output = command
            .stdin(Stdio::null())
            .kill_on_drop(true)
            .output()
            .await
            .map_err(|err| Error::tool("yt-dlp", &self.program, err))?;

        let stderr = String::from_utf8_lossy(&output.stderr);
        let diagnostics = Diagnostics::parse(&stderr);
        diagnostics.warnings.iter().for_each(|w| self.log_once(w));
        let error = (!output.status.success() || !diagnostics.errors.is_empty()).then(|| {
            let message = diagnostics
                .errors
                .last()
                .copied()
                .or(diagnostics.last_line)
                .unwrap_or("yt-dlp failed");
            Error::Source(format!("{url}: {message}"))
        });
        Ok(DownloadOutput {
            bytes: output.stdout,
            error,
        })
    }

    fn log_once(&self, message: &str) {
        let first = self
            .logged
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(message.to_owned());
        if first {
            tracing::warn!("yt-dlp: {message}");
        }
    }
}

struct DownloadOutput {
    bytes: Vec<u8>,
    error: Option<Error>,
}

impl DownloadOutput {
    fn complete(self) -> Result<Vec<u8>> {
        match self.error {
            Some(e) => Err(e),
            None => Ok(self.bytes),
        }
    }
}

/// The parts of yt-dlp's stderr worth reporting.
#[derive(Debug, Default, PartialEq)]
struct Diagnostics<'a> {
    /// `WARNING:` lines, without the prefix.
    warnings: Vec<&'a str>,
    /// `ERROR:` lines, without the prefix.
    errors: Vec<&'a str>,
    /// The last non-empty line, for failures that print no `ERROR:` line.
    last_line: Option<&'a str>,
}

impl<'a> Diagnostics<'a> {
    fn parse(stderr: &'a str) -> Self {
        let mut diagnostics = Self::default();
        for line in stderr
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
        {
            if let Some(warning) = line.strip_prefix("WARNING:") {
                diagnostics.warnings.push(warning.trim_start());
            } else if let Some(error) = line.strip_prefix("ERROR:") {
                diagnostics.errors.push(error.trim_start());
            }
            diagnostics.last_line = Some(line);
        }
        diagnostics
    }
}

fn flatten<'a>(value: &'a Value, out: &mut Vec<&'a Value>) {
    match value.get("entries").and_then(Value::as_array) {
        Some(entries) => {
            for entry in entries.iter().filter(|e| e.is_object()) {
                flatten(entry, out);
            }
        }
        None => out.push(value),
    }
}

fn unavailable(entry: &Value) -> Option<&'static str> {
    let field = |key: &str| entry.get(key).and_then(Value::as_str);
    match field("title") {
        Some("[Private video]") => return Some("private"),
        Some("[Deleted video]") => return Some("deleted"),
        _ => {}
    }
    match field("availability") {
        Some("private") => return Some("private"),
        Some("premium_only") => return Some("premium only"),
        Some("subscriber_only") => return Some("subscribers only"),
        Some("needs_auth") => return Some("needs authentication"),
        _ => {}
    }
    match field("live_status") {
        Some("is_upcoming") => Some("upcoming"),
        Some("is_live") => Some("live"),
        _ => None,
    }
}

/// Makes an id safe to use as a file stem.
fn sanitize(id: &str) -> String {
    let cleaned: String = id
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect();
    let trimmed = cleaned.trim_matches(|c| c == '.' || c == ' ');
    if trimmed.is_empty() {
        "item".to_owned()
    } else {
        trimmed.to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn flattens_nested_playlists_and_skips_unavailable() {
        let info = json!({
            "_type": "playlist", "id": "PL1",
            "entries": [
                {"id": "a", "title": "A", "url": "https://www.youtube.com/watch?v=a"},
                {"_type": "playlist", "id": "PL2", "entries": [
                    {"id": "b", "title": "B", "url": "https://www.youtube.com/watch?v=b"},
                    {"id": "c", "title": "[Private video]", "url": "https://www.youtube.com/watch?v=c"},
                    null
                ]},
                {"id": "d", "title": "D", "live_status": "is_upcoming", "url": "x"},
            ]
        });
        let mut entries = Vec::new();
        flatten(&info, &mut entries);
        let ids: Vec<_> = entries
            .iter()
            .filter(|e| unavailable(e).is_none())
            .map(|e| e["id"].as_str().unwrap())
            .collect();
        assert_eq!(ids, ["a", "b"]);
    }

    #[test]
    fn splits_stderr_into_warnings_and_errors() {
        let stderr = "\
WARNING: [youtube] No supported JavaScript runtime could be found.
[youtube] x: Downloading webpage

ERROR: [youtube] a: Private video
ERROR: [youtube] b: Video unavailable
";
        assert_eq!(
            Diagnostics::parse(stderr),
            Diagnostics {
                warnings: vec!["[youtube] No supported JavaScript runtime could be found."],
                errors: vec![
                    "[youtube] a: Private video",
                    "[youtube] b: Video unavailable"
                ],
                last_line: Some("ERROR: [youtube] b: Video unavailable"),
            }
        );
        assert_eq!(Diagnostics::parse(" \n"), Diagnostics::default());
    }

    #[tokio::test]
    async fn check_reports_missing_program() {
        let missing = YtDlp::new(".").program("/nonexistent/yt-dlp");
        let err = missing.check().await.unwrap_err();
        assert!(
            matches!(&err, Error::ToolUnavailable { tool: "yt-dlp", source, .. }
                if source.kind() == std::io::ErrorKind::NotFound),
            "{err:?}"
        );
        let resolved = missing.resolve("https://example.com/x").await.unwrap_err();
        assert!(
            matches!(resolved, Error::ToolUnavailable { .. }),
            "{resolved:?}"
        );
    }

    #[test]
    fn publish_without_links_preserves_existing_files() {
        for kind in [
            std::io::ErrorKind::Unsupported,
            std::io::ErrorKind::PermissionDenied,
        ] {
            let dir = tempfile::tempdir().unwrap();
            let source = dir.path().join("staged.wav");
            let target = dir.path().join("talk.wav");
            let occupied = dir.path().join("talk-2.wav");
            std::fs::write(&source, b"fresh").unwrap();
            std::fs::write(&target, b"original").unwrap();
            std::fs::write(&occupied, b"another").unwrap();

            let published = publish_with(&source, &target, |_, _| Err(kind.into())).unwrap();

            assert_eq!(published, dir.path().join("talk-3.wav"));
            assert_eq!(std::fs::read(published).unwrap(), b"fresh");
            assert_eq!(std::fs::read(target).unwrap(), b"original");
            assert_eq!(std::fs::read(occupied).unwrap(), b"another");
        }
    }

    #[test]
    fn failed_download_copy_removes_only_its_own_partial_file() {
        use std::io::{ErrorKind, Read};

        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(ErrorKind::UnexpectedEof.into())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("talk.wav");
        let err = copy_new(b"partial".as_slice().chain(Broken), &path).unwrap_err();
        assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
        assert!(!path.exists());

        std::fs::write(&path, b"existing").unwrap();
        assert_eq!(
            copy_new(Broken, &path).unwrap_err().kind(),
            ErrorKind::AlreadyExists
        );
        assert_eq!(std::fs::read(&path).unwrap(), b"existing");
    }

    #[tokio::test]
    async fn only_reuse_unchanged_audio_from_the_same_url() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("talk.1.wav");
        let new = dir.path().join("fresh.wav");
        std::fs::write(&file, b"old").unwrap();
        std::fs::write(&new, b"new").unwrap();
        let published = publish_download(&new, &file).unwrap();
        assert_eq!(published, dir.path().join("talk.1-2.wav"));
        assert_eq!(std::fs::read(&file).unwrap(), b"old");
        let cache = DownloadCache::new(dir.path(), "https://a/talk", &[]);
        cache.record(&published).await;
        assert_eq!(
            cache.lookup().await,
            Some(published.canonicalize().unwrap())
        );
        assert!(
            DownloadCache::new(dir.path(), "https://b/talk", &[])
                .lookup()
                .await
                .is_none()
        );
        std::fs::write(&published, b"bad").unwrap();
        assert!(cache.lookup().await.is_none());
    }

    #[tokio::test]
    async fn metadata_preserves_same_named_transcript() {
        let dir = tempfile::tempdir().unwrap();
        let transcript = dir.path().join("list.info.json");
        std::fs::write(&transcript, "[]").unwrap();
        let json = br#"{"id":"list","entries":[]}"#;
        YtDlp::new(dir.path())
            .save_metadata(true)
            .items("https://example.org", json)
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(transcript).unwrap(), "[]");
        let saved = std::fs::read(dir.path().join(".tafrigh-metadata/list.info.json")).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&saved).unwrap()["id"],
            "list"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn errors_need_usable_playlist_entries() {
        let yt = YtDlp::new(".").program("sh");
        for (body, exit) in [
            ("null", 1),
            (r#"{"entries":[]}"#, 0),
            (r#"{"entries":[null]}"#, 1),
        ] {
            let script = format!("echo '{body}'; echo 'ERROR: HTTP 404' >&2; exit {exit}");
            assert!(yt.list(["-c", &script], "url").await.is_err());
        }
        assert_eq!(
            yt.list(["-c", r#"echo '{"entries":[]}'"#], "url")
                .await
                .unwrap()
                .len(),
            0
        );
        assert_eq!(
            yt.list(
                [
                    "-c",
                    r#"echo '{"entries":[null,{"id":"ok","url":"u"}]}';exit 1"#
                ],
                "url"
            )
            .await
            .unwrap()
            .len(),
            1
        );
    }

    #[tokio::test]
    async fn distinct_playlist_entries_can_share_a_filename() {
        let entries = br#"{"entries":[{"id":"a:b","url":"first"},{"id":"a_b","url":"second"},{"id":"a:b","url":"first"}]}"#;
        let items = YtDlp::new(".").items("list", entries).await.unwrap();
        assert_eq!(
            items
                .iter()
                .map(|item| item.link.as_deref())
                .collect::<Vec<_>>(),
            [Some("first"), Some("second")]
        );
    }

    #[test]
    fn sanitizes_ids() {
        assert_eq!(sanitize("a/b:c"), "a_b_c");
        assert_eq!(sanitize(".."), "item");
    }
}
