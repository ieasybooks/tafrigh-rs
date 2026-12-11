use std::sync::Arc;

/// Errors loading or running a Cohere model.
#[derive(Debug, thiserror::Error)]
pub enum CohereError {
    /// Invalid settings or an unavailable requested device.
    #[error("invalid Cohere configuration: {0}")]
    Config(String),
    /// Reading a model file failed.
    #[error("Cohere file error: {0}")]
    Io(#[from] std::io::Error),
    /// The native model or session could not be loaded.
    #[error("could not load Cohere model: {0}")]
    Load(#[from] transcribe_cpp::Error),
    /// Native inference failed; includes truncated or repetition-stopped output.
    #[error("Cohere recognition failed: {0}")]
    Inference(#[source] Arc<transcribe_cpp::Error>),
    /// A blocking task panicked or was cancelled.
    #[error("Cohere task failed: {0}")]
    Task(#[from] tokio::task::JoinError),
    /// The inference worker stopped before returning a result.
    #[error("the Cohere inference worker stopped before returning a result")]
    WorkerStopped,
    /// Resolving the model cache or downloading and verifying a model failed.
    #[error(transparent)]
    Download(#[from] tafrigh::models::ModelDownloadError),
}
