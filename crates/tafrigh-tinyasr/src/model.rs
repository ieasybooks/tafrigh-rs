use std::io::Read as _;
use std::path::Path;

use flate2::read::GzDecoder;
pub use tafrigh::models::DownloadProgress;
use tafrigh::models::{ModelMetadata, download, model_folder};

use crate::TinyAsrError;

/// Commit of the TinyASR repository the model files come from; the same commit as the bundled
/// library source.
pub const MODEL_REVISION: &str = "d3834d1ef2eaee087522bed93b2a01e93cf98518";
const MODEL_FOLDER: &str = "tinyasr";

/// The Arabic recognizer, gzip-compressed as published.
const ASR: ModelMetadata = ModelMetadata {
    filename: "ar.tzf.gz",
    sha256: "5fe1ead077de58c3ad899b9ca8f25bf64797872ca8f8a380d41a8ed927e8cbb4",
    size: 31_288_207,
};
/// The Silero VAD that TinyASR uses to find pauses, gzip-compressed as published.
const VAD: ModelMetadata = ModelMetadata {
    filename: "silero_vad.onnx.gz",
    sha256: "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
    size: 1_936_861,
};

/// The two model files, uncompressed.
pub(crate) struct ModelBytes {
    pub asr: Vec<u8>,
    pub vad: Vec<u8>,
}

/// Downloads both files if needed and returns them uncompressed. An existing file of the
/// expected size is reused without hashing; only downloads are SHA-256 verified.
pub(crate) async fn fetch(
    model_dir: Option<&Path>,
    progress: &(dyn Fn(DownloadProgress) + Send + Sync),
) -> Result<ModelBytes, TinyAsrError> {
    let directory = model_folder(model_dir, MODEL_FOLDER)?;
    let base_url =
        format!("https://raw.githubusercontent.com/dkaraush/tinyasr/{MODEL_REVISION}/models");
    let asr = download(&directory, ASR, &base_url, progress).await?;
    let vad = download(&directory, VAD, &base_url, progress).await?;
    let (asr, vad) =
        tokio::task::spawn_blocking(move || Ok::<_, TinyAsrError>((gunzip(&asr)?, gunzip(&vad)?)))
            .await??;
    Ok(ModelBytes { asr, vad })
}

fn gunzip(path: &Path) -> Result<Vec<u8>, TinyAsrError> {
    let mut bytes = Vec::new();
    GzDecoder::new(std::fs::File::open(path)?).read_to_end(&mut bytes)?;
    Ok(bytes)
}
