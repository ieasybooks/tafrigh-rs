//! What the local model backends share, enabled by the `models` feature: where a model runs,
//! the model cache, and verified downloads.

use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::Duration;

use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

/// Native inference threads the ggml runtime of the GGUF backends can use at most.
pub const MAX_THREADS: usize = 512;

/// Automatic CPU budget for local recognizers, respecting process constraints.
pub fn available_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(MAX_THREADS)
}

/// Wait for an inference reply, including a reply that raced a worker shutdown.
/// A queue permit reserved before shutdown can leave a sender alive after the
/// last worker has gone, so the reply alone cannot guarantee termination.
pub async fn worker_reply<T>(
    mut result: tokio::sync::oneshot::Receiver<T>,
    closed: impl Future<Output = ()>,
) -> Option<T> {
    tokio::select! {
        biased;
        answer=&mut result=>answer.ok(),
        ()=closed=>result.try_recv().ok(),
    }
}

/// Where a local model runs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Device {
    /// The first GPU this build supports, or the CPU if there is none or loading fails.
    #[default]
    Auto,
    /// The CPU.
    Cpu,
    /// The first GPU; never falls back to the CPU.
    Gpu,
    /// The zero-based Nth GPU; never falls back to the CPU.
    GpuIndex(usize),
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Cpu => f.write_str("cpu"),
            Self::Gpu => f.write_str("gpu"),
            Self::GpuIndex(index) => write!(f, "gpu:{index}"),
        }
    }
}

impl Device {
    /// The GPU this setting runs on, from the build's `gpus` in their native order, or `None`
    /// for the CPU, including when `Auto` finds no GPU. Fails when a required GPU is missing.
    pub fn pick<T>(self, gpus: impl IntoIterator<Item = T>) -> Result<Option<T>, MissingGpu> {
        let index = match self {
            Self::Cpu => return Ok(None),
            Self::Auto | Self::Gpu => 0,
            Self::GpuIndex(index) => index,
        };
        match gpus.into_iter().nth(index) {
            None if self != Self::Auto => Err(MissingGpu(index)),
            gpu => Ok(gpu),
        }
    }

    /// Whether a GPU that fails to load the model falls back to the CPU.
    pub fn falls_back(self) -> bool {
        self == Self::Auto
    }
}

/// A required GPU, counting from 0, that this build or machine doesn't have.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("GPU {0} is unavailable; use a GPU-enabled build and a working driver, or select cpu")]
pub struct MissingGpu(pub usize);

/// A device name other than `auto`, `cpu`, `gpu` or `gpu:N`.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("invalid device {0:?}; expected auto, cpu, gpu or gpu:N")]
pub struct InvalidDevice(pub String);

impl FromStr for Device {
    type Err = InvalidDevice;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            _ => value
                .strip_prefix("gpu:")
                .filter(|index| !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|index| index.parse().ok())
                .map(Self::GpuIndex)
                .ok_or_else(|| InvalidDevice(value.into())),
        }
    }
}

/// A pinned model file: its name, size and SHA-256.
#[derive(Debug, Clone, Copy)]
pub struct ModelMetadata {
    /// Filename inside the model repository and cache folder.
    pub filename: &'static str,
    /// SHA-256 of the complete file, verified before cache publication.
    pub sha256: &'static str,
    /// Exact expected file length in bytes.
    pub size: u64,
}

/// Errors resolving the cache or downloading a pinned model file.
#[derive(Debug, thiserror::Error)]
pub enum ModelDownloadError {
    /// No platform cache directory is available.
    #[error("could not determine a cache directory; set model_dir")]
    CacheDirectory,
    /// Filesystem operation failed.
    #[error("model file error: {0}")]
    Io(#[from] std::io::Error),
    /// Network, HTTP status or response-stream failure.
    #[error("model download failed: {0}")]
    Download(#[from] reqwest::Error),
    /// Download length differs from the pinned size.
    #[error("model {filename} has {actual} downloaded bytes; expected {expected}")]
    DownloadSize {
        /// Model filename.
        filename: String,
        /// Pinned size.
        expected: u64,
        /// Received size.
        actual: u64,
    },
    /// Download digest differs from the pinned SHA-256.
    #[error("model {filename} failed SHA-256 verification: expected {expected}, got {actual}")]
    DownloadHash {
        /// Model filename.
        filename: String,
        /// Pinned digest.
        expected: String,
        /// Received digest.
        actual: String,
    },
}

/// Bytes received for one model download. `total` is the pinned expected file size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    /// Bytes received so far.
    pub downloaded: u64,
    /// Expected total bytes.
    pub total: u64,
}

/// Platform cache folder with `tafrigh/models` appended.
///
/// Linux respects `XDG_CACHE_HOME` and otherwise uses `~/.cache`; macOS uses
/// `~/Library/Caches`. No tafrigh-specific environment variable is read.
pub fn default_model_dir() -> Result<PathBuf, ModelDownloadError> {
    dirs::cache_dir()
        .map(|directory| directory.join("tafrigh/models"))
        .ok_or(ModelDownloadError::CacheDirectory)
}

/// The cache folder of one model: `folder` inside `model_dir`, or inside [`default_model_dir`]
/// when there is no override.
pub fn model_folder(model_dir: Option<&Path>, folder: &str) -> Result<PathBuf, ModelDownloadError> {
    Ok(match model_dir {
        Some(directory) => directory.join(folder),
        None => default_model_dir()?.join(folder),
    })
}

/// The download URL of the folder holding a Hugging Face repository's files at `revision`.
pub fn hugging_face(repository: &str, revision: &str) -> String {
    format!("https://huggingface.co/{repository}/resolve/{revision}")
}

/// SHA-256 for logging or verifying the exact model used. Reads in bounded blocks.
pub fn file_sha256(path: &Path) -> std::io::Result<String> {
    crate::files::digest(path).map(|bytes| crate::files::hex(&bytes))
}

/// Describes a pinned download or conversion. Only public revision identifiers belong in source.
pub struct CacheEntry {
    /// Expected output, including the converted digest for a conversion.
    pub file: ModelMetadata,
    /// Repository revision or source fingerprint.
    pub source: String,
    /// Conversion identity, if the cached bytes differ from the downloaded bytes.
    pub conversion: Option<&'static str>,
}

impl CacheEntry {
    fn receipt(&self) -> String {
        serde_json::json!({"source":self.source,"sha256":self.file.sha256,"conversion":self.conversion}).to_string()
    }

    fn receipt_path(&self, directory: &Path) -> PathBuf {
        directory.join(format!("{}.tafrigh.json", self.file.filename))
    }

    async fn cached(&self, directory: &Path, verify: bool) -> Result<bool, ModelDownloadError> {
        let path = directory.join(self.file.filename);
        match tokio::fs::metadata(&path).await {
            Ok(meta) if meta.is_file() && meta.len() == self.file.size => {}
            Ok(_) => return Ok(false),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e.into()),
        }
        match tokio::fs::read_to_string(self.receipt_path(directory)).await {
            Ok(value) if value != self.receipt() => return Ok(false),
            Ok(_) => {}
            // Legacy caches also work offline.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        if !verify {
            return Ok(true);
        }
        let digest = tokio::task::spawn_blocking(move || file_sha256(&path))
            .await
            .map_err(std::io::Error::other)??;
        Ok(digest == self.file.sha256)
    }

    /// Returns the existing entry or exclusive publication rights on a cache miss.
    pub async fn acquire(&self, directory: &Path) -> Result<CacheAccess, ModelDownloadError> {
        self.acquire_with(directory, verify_models()).await
    }

    async fn acquire_with(
        &self,
        directory: &Path,
        verify: bool,
    ) -> Result<CacheAccess, ModelDownloadError> {
        let destination = directory.join(self.file.filename);
        if self.cached(directory, verify).await? {
            return Ok(CacheAccess::Hit(destination));
        }
        tokio::fs::create_dir_all(directory).await?;
        let guard = lock(&directory.join(format!("{}.lock", self.file.filename))).await?;
        if self.cached(directory, verify).await? {
            return Ok(CacheAccess::Hit(destination));
        }
        Ok(CacheAccess::Miss(CacheWriter {
            destination,
            receipt_path: self.receipt_path(directory),
            receipt: self.receipt(),
            _lock: guard,
        }))
    }
}

/// Outcome of looking up a pinned cache entry.
#[derive(Debug)]
pub enum CacheAccess {
    /// A usable file was found, possibly after another process finished writing it.
    Hit(PathBuf),
    /// The caller has exclusive permission to publish this entry.
    Miss(CacheWriter),
}

/// Binds the writer lock and receipt to the destination checked during acquisition.
#[derive(Debug)]
pub struct CacheWriter {
    destination: PathBuf,
    receipt_path: PathBuf,
    receipt: String,
    _lock: std::fs::File,
}

impl CacheWriter {
    /// Publish verified bytes from a staging file on the same filesystem.
    pub fn publish(self, part: &Path) -> std::io::Result<PathBuf> {
        use std::io::Write;
        let directory = self.destination.parent().expect("cache directory");
        let mut receipt = tempfile::NamedTempFile::new_in(directory)?;
        receipt.write_all(self.receipt.as_bytes())?;
        std::fs::rename(part, &self.destination)?;
        receipt.persist(self.receipt_path).map_err(|e| e.error)?;
        Ok(self.destination)
    }
}

fn verify_models() -> bool {
    std::env::var_os("TAFRIGH_VERIFY_MODELS").as_deref() == Some("1".as_ref())
}

/// Downloads a pinned file, checking its length and SHA-256 before publishing it.
///
/// Matching cache hits are rehashed when `TAFRIGH_VERIFY_MODELS=1`. Concurrent callers
/// share a filesystem lock; stale partial downloads are restarted. `base_url` names the
/// directory containing `metadata.filename`. The callback should return promptly.
pub async fn download(
    directory: &Path,
    metadata: ModelMetadata,
    base_url: &str,
    progress: &(dyn Fn(DownloadProgress) + Send + Sync),
) -> Result<PathBuf, ModelDownloadError> {
    download_with(directory, metadata, base_url, progress, verify_models()).await
}

async fn download_with(
    directory: &Path,
    metadata: ModelMetadata,
    base_url: &str,
    progress: &(dyn Fn(DownloadProgress) + Send + Sync),
    verify: bool,
) -> Result<PathBuf, ModelDownloadError> {
    let entry = CacheEntry {
        file: metadata,
        source: base_url.to_owned(),
        conversion: None,
    };
    let writer = match entry.acquire_with(directory, verify).await? {
        CacheAccess::Hit(path) => return Ok(path),
        CacheAccess::Miss(writer) => writer,
    };
    // Remove legacy partials while holding the lock. A cancelled Tokio operation can
    // outlive that lock, so each new attempt must own its file and cleanup path.
    let _ = std::fs::remove_file(directory.join(format!("{}.part", metadata.filename)));
    let (file, part) = tempfile::NamedTempFile::new_in(directory)?.into_parts();
    download_part(
        tokio::fs::File::from_std(file),
        metadata,
        base_url,
        progress,
    )
    .await?;
    Ok(writer.publish(&part)?)
}

/// Locks `path` for this process, waiting while another download holds it.
///
/// Waiting polls instead of blocking a thread: the download that holds the lock needs Tokio's
/// blocking threads for its file operations, so blocking one per waiter could leave it none.
async fn lock(path: &Path) -> Result<std::fs::File, ModelDownloadError> {
    let file = tokio::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)
        .await?
        .into_std()
        .await;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(std::fs::TryLockError::WouldBlock) => {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            Err(std::fs::TryLockError::Error(error)) => return Err(error.into()),
        }
    }
}

async fn download_part(
    mut file: tokio::fs::File,
    metadata: ModelMetadata,
    base_url: &str,
    progress: &(dyn Fn(DownloadProgress) + Send + Sync),
) -> Result<(), ModelDownloadError> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(60))
        .user_agent(concat!("tafrigh/", env!("CARGO_PKG_VERSION")))
        .build()?;
    let url = format!("{}/{}", base_url.trim_end_matches('/'), metadata.filename);
    let mut response = client.get(url).send().await?.error_for_status()?;
    let mut hasher = Sha256::new();
    let mut downloaded = 0;
    progress(DownloadProgress {
        downloaded,
        total: metadata.size,
    });
    while let Some(bytes) = response.chunk().await? {
        downloaded += bytes.len() as u64;
        if downloaded > metadata.size {
            return Err(ModelDownloadError::DownloadSize {
                filename: metadata.filename.into(),
                expected: metadata.size,
                actual: downloaded,
            });
        }
        hasher.update(&bytes);
        file.write_all(&bytes).await?;
        progress(DownloadProgress {
            downloaded,
            total: metadata.size,
        });
    }
    if downloaded != metadata.size {
        return Err(ModelDownloadError::DownloadSize {
            filename: metadata.filename.into(),
            expected: metadata.size,
            actual: downloaded,
        });
    }
    let actual = crate::files::hex(&hasher.finalize());
    if actual != metadata.sha256 {
        return Err(ModelDownloadError::DownloadHash {
            filename: metadata.filename.into(),
            expected: metadata.sha256.into(),
            actual,
        });
    }
    file.flush().await?;
    file.sync_all().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    const TEST_MODEL: ModelMetadata = ModelMetadata {
        filename: "tiny.gguf",
        sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        size: 3,
    };

    #[test]
    fn devices_pick_their_gpu_and_only_auto_falls_back() {
        let gpus = || ["first", "second"];
        assert_eq!(Device::Cpu.pick(gpus()), Ok(None));
        assert_eq!(Device::Auto.pick(gpus()), Ok(Some("first")));
        assert_eq!(Device::Gpu.pick(gpus()), Ok(Some("first")));
        assert_eq!(Device::GpuIndex(1).pick(gpus()), Ok(Some("second")));
        assert_eq!(Device::GpuIndex(2).pick(gpus()), Err(MissingGpu(2)));
        assert_eq!(Device::Auto.pick(Vec::<&str>::new()), Ok(None));
        assert_eq!(Device::Gpu.pick(Vec::<&str>::new()), Err(MissingGpu(0)));
        assert!(Device::Auto.falls_back());
        assert!(!Device::Gpu.falls_back() && !Device::Cpu.falls_back());
    }

    #[test]
    fn parses_only_supported_devices() {
        for device in ["auto", "cpu", "gpu", "gpu:0", "gpu:12"] {
            assert_eq!(device.parse::<Device>().unwrap().to_string(), device);
        }
        for invalid in ["cuda", "gpu:", "gpu:-1", "gpu:+1", "gpu:one"] {
            assert_eq!(
                invalid.parse::<Device>(),
                Err(InvalidDevice(invalid.into()))
            );
        }
    }

    #[tokio::test]
    async fn download_verifies_publishes_and_reports_progress() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/tiny.gguf"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"abc"))
            .expect(1)
            .mount(&server)
            .await;
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("tiny.gguf.part"), b"stale partial").unwrap();
        let updates = Mutex::new(Vec::new());
        let result = download(directory.path(), TEST_MODEL, &server.uri(), &|value| {
            updates.lock().unwrap().push(value);
        })
        .await
        .unwrap();
        assert_eq!(std::fs::read(result).unwrap(), b"abc");
        assert!(!directory.path().join("tiny.gguf.part").exists());
        let updates = updates.into_inner().unwrap();
        assert_eq!(updates.first().unwrap().downloaded, 0);
        assert_eq!(
            updates.last().unwrap(),
            &DownloadProgress {
                downloaded: 3,
                total: 3
            }
        );
    }

    #[test]
    fn cancelled_cleanup_cannot_unlink_the_next_download() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let server = MockServer::start().await;
            Mock::given(method("GET"))
                .respond_with(ResponseTemplate::new(200).insert_header("content-length", "0"))
                .mount(&server)
                .await;
            let directory = tempfile::tempdir().unwrap();
            let (release, wait) = std::sync::mpsc::channel();
            let wait = Mutex::new(Some(wait));
            let started = tokio::sync::Notify::new();
            let progress = |_| {
                // Put a gate ahead of any queued cleanup on the sole blocking worker.
                let wait = wait.lock().unwrap().take().unwrap();
                tokio::task::spawn_blocking(move || wait.recv_timeout(Duration::from_secs(5)));
                started.notify_one();
            };
            let url = server.uri();
            tokio::select! {
                result = download(directory.path(), TEST_MODEL, &url, &progress) => {
                    assert!(matches!(result, Err(ModelDownloadError::DownloadSize { .. })));
                }
                () = started.notified() => {} // Cancel while cleanup is pending.
            }

            let lock = std::fs::File::open(directory.path().join("tiny.gguf.lock")).unwrap();
            lock.try_lock().unwrap();
            let replacement = directory.path().join("tiny.gguf.part");
            std::fs::write(&replacement, b"abc").unwrap();
            release.send(()).unwrap();
            // Drain any operations queued by the cancelled download.
            tokio::task::spawn_blocking(|| {}).await.unwrap();
            assert_eq!(std::fs::read(replacement).unwrap(), b"abc");
        });
    }

    #[tokio::test]
    async fn hash_mismatch_deletes_the_partial_file() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"bad"))
            .expect(1)
            .mount(&server)
            .await;
        let directory = tempfile::tempdir().unwrap();
        let error = download(directory.path(), TEST_MODEL, &server.uri(), &|_| {})
            .await
            .unwrap_err();
        assert!(matches!(error, ModelDownloadError::DownloadHash { .. }));
        // Only the cache lock survives a failed download.
        assert_eq!(directory.path().read_dir().unwrap().count(), 1);
        assert!(!directory.path().join("tiny.gguf").exists());
        assert!(!directory.path().join("tiny.gguf.part").exists());
    }

    #[tokio::test]
    async fn short_stream_is_never_published() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"ab"))
            .expect(1)
            .mount(&server)
            .await;
        let directory = tempfile::tempdir().unwrap();
        let error = download(directory.path(), TEST_MODEL, &server.uri(), &|_| {})
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            ModelDownloadError::DownloadSize {
                expected: 3,
                actual: 2,
                ..
            }
        ));
        assert!(!directory.path().join("tiny.gguf").exists());
        assert!(!directory.path().join("tiny.gguf.part").exists());
    }

    #[tokio::test]
    async fn verify_cache_repairs_same_size_corruption() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"abc"))
            .expect(1)
            .mount(&server)
            .await;
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(TEST_MODEL.filename), b"abd").unwrap();
        for _ in 0..2 {
            let path = download_with(dir.path(), TEST_MODEL, &server.uri(), &|_| {}, true)
                .await
                .unwrap();
            assert_eq!(std::fs::read(path).unwrap(), b"abc");
        }
    }

    #[tokio::test]
    async fn verify_cache_refreshes_changed_converter() {
        let dir = tempfile::tempdir().unwrap();
        let mut entry = CacheEntry {
            file: TEST_MODEL,
            source: "revision".into(),
            conversion: Some("one"),
        };
        let CacheAccess::Miss(writer) = entry.acquire(dir.path()).await.unwrap() else {
            panic!("unexpected hit")
        };
        let part = dir.path().join("part");
        std::fs::write(&part, b"abc").unwrap();
        writer.publish(&part).unwrap();
        assert!(matches!(
            entry.acquire(dir.path()).await.unwrap(),
            CacheAccess::Hit(_)
        ));
        entry.conversion = Some("two");
        assert!(matches!(
            entry.acquire(dir.path()).await.unwrap(),
            CacheAccess::Miss(_)
        ));
    }

    #[tokio::test]
    async fn verify_cache_refreshes_changed_revision() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"abc"))
            .expect(2)
            .mount(&server)
            .await;
        let dir = tempfile::tempdir().unwrap();
        for rev in ["v1", "v1", "v2"] {
            download(
                dir.path(),
                TEST_MODEL,
                &format!("{}/{rev}", server.uri()),
                &|_| {},
            )
            .await
            .unwrap();
        }
    }

    #[tokio::test]
    async fn cached_file_with_expected_size_skips_network_and_hashing() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(500))
            .expect(0)
            .mount(&server)
            .await;
        let directory = tempfile::tempdir().unwrap();
        let expected = directory.path().join("tiny.gguf");
        std::fs::write(&expected, b"xyz").unwrap();
        assert_eq!(
            download_with(
                directory.path(),
                TEST_MODEL,
                &server.uri(),
                &|_| panic!("cached file should not report a download"),
                false
            )
            .await
            .unwrap(),
            expected
        );
    }

    #[test]
    fn waiting_for_the_lock_leaves_blocking_threads_to_the_download() {
        // With one blocking thread, a waiter that blocked on the lock would keep the
        // download holding it from writing its file.
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .max_blocking_threads(1)
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let server = MockServer::start().await;
            Mock::given(method("GET"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_bytes(b"abc")
                        .set_delay(Duration::from_millis(200)),
                )
                .expect(1)
                .mount(&server)
                .await;
            let directory = tempfile::tempdir().unwrap().keep();
            let start = |directory: PathBuf, url: String| {
                tokio::spawn(async move { download(&directory, TEST_MODEL, &url, &|_| {}).await })
            };
            let first = start(directory.clone(), server.uri());
            // Start the second download once the first holds the lock and waits for the server.
            while server
                .received_requests()
                .await
                .unwrap_or_default()
                .is_empty()
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            let second = start(directory.clone(), server.uri());
            let both = tokio::time::timeout(Duration::from_secs(10), async {
                (first.await.unwrap(), second.await.unwrap())
            })
            .await
            .expect("the downloads deadlocked");
            assert_eq!(both.0.unwrap(), both.1.unwrap());
            std::fs::remove_dir_all(directory).unwrap();
        });
    }

    #[tokio::test]
    async fn concurrent_downloads_share_one_verified_file() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(b"abc")
                    .set_delay(Duration::from_millis(30)),
            )
            .expect(1)
            .mount(&server)
            .await;
        let directory = tempfile::tempdir().unwrap();
        let url = server.uri();
        let (first, second) = tokio::join!(
            download(directory.path(), TEST_MODEL, &url, &|_| {}),
            download(directory.path(), TEST_MODEL, &url, &|_| {})
        );
        assert_eq!(first.unwrap(), second.unwrap());
    }

    #[tokio::test]
    async fn http_error_keeps_existing_invalid_file_and_never_publishes() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(503))
            .expect(1)
            .mount(&server)
            .await;
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("tiny.gguf"), b"invalid").unwrap();
        let error = download(directory.path(), TEST_MODEL, &server.uri(), &|_| {})
            .await
            .unwrap_err();
        assert!(matches!(error, ModelDownloadError::Download(_)));
        assert_eq!(
            std::fs::read(directory.path().join("tiny.gguf")).unwrap(),
            b"invalid"
        );
    }
}
