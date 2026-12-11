/// Errors loading or running TinyASR.
#[derive(Debug, thiserror::Error)]
pub enum TinyAsrError {
    /// Reading a model file failed.
    #[error("TinyASR file error: {0}")]
    Io(#[from] std::io::Error),
    /// Resolving the model cache or downloading and verifying a model failed.
    #[error(transparent)]
    Download(#[from] tafrigh::models::ModelDownloadError),
    /// A setting is out of range.
    #[error("invalid TinyASR configuration: {0}")]
    Config(String),
    /// TinyASR rejected its model files.
    #[error("could not load TinyASR models: {0}")]
    Load(&'static str),
    /// A recognition task panicked or was cancelled.
    #[error("TinyASR task failed: {0}")]
    Task(#[from] tokio::task::JoinError),
}
