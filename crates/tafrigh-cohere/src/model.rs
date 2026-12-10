use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

pub use tafrigh::models::{DownloadProgress, ModelMetadata};
use tafrigh::models::{download, hugging_face, model_folder};

use crate::CohereError;

/// Immutable revision of the official transcribe.cpp GGUF distribution of Cohere Transcribe
/// Arabic 07-2026 (V1).
pub const MODEL_REVISION: &str = "11a54d6895f94cce78d0ece142b8e552e7822539";
/// Immutable revision of the official transcribe.cpp GGUF distribution of Cohere Transcribe 2.0.
pub const V2_MODEL_REVISION: &str = "c5ee570b152bafdede71a08da15a10526d889209";

/// Published Cohere GGUF variants: Cohere Transcribe Arabic 07-2026 (V1) and Cohere
/// Transcribe 2.0 (V2), each in six precisions. V1 `Q8_0` is the default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ModelVariant {
    /// V1, brain floating point, 16-bit weights.
    Bf16,
    /// V1, half-precision floating point weights.
    F16,
    /// V1, eight-bit quantization, the default balance of size and accuracy.
    #[default]
    Q8,
    /// V1, six-bit K quantization.
    Q6K,
    /// V1, mixed five-bit K quantization.
    Q5KM,
    /// V1, mixed four-bit K quantization, the smallest V1 variant.
    Q4KM,
    /// V2, brain floating point, 16-bit weights.
    V2Bf16,
    /// V2, half-precision floating point weights.
    V2F16,
    /// V2, eight-bit quantization.
    V2Q8,
    /// V2, six-bit K quantization.
    V2Q6K,
    /// V2, mixed five-bit K quantization.
    V2Q5KM,
    /// V2, mixed four-bit K quantization, the smallest variant.
    V2Q4KM,
}

impl ModelVariant {
    /// All supported variants: V1 then V2, each in decreasing precision order.
    pub const ALL: [Self; 12] = [
        Self::Bf16,
        Self::F16,
        Self::Q8,
        Self::Q6K,
        Self::Q5KM,
        Self::Q4KM,
        Self::V2Bf16,
        Self::V2F16,
        Self::V2Q8,
        Self::V2Q6K,
        Self::V2Q5KM,
        Self::V2Q4KM,
    ];

    /// Name accepted by model selection.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Q8 => "q8_0",
            Self::Q6K => "q6_k",
            Self::Q5KM => "q5_k_m",
            Self::Q4KM => "q4_k_m",
            Self::V2Bf16 => "v2-bf16",
            Self::V2F16 => "v2-f16",
            Self::V2Q8 => "v2-q8_0",
            Self::V2Q6K => "v2-q6_k",
            Self::V2Q5KM => "v2-q5_k_m",
            Self::V2Q4KM => "v2-q4_k_m",
        }
    }

    /// Whether this is a Cohere Transcribe 2.0 variant.
    pub fn is_v2(self) -> bool {
        matches!(
            self,
            Self::V2Bf16 | Self::V2F16 | Self::V2Q8 | Self::V2Q6K | Self::V2Q5KM | Self::V2Q4KM
        )
    }

    /// Hugging Face repository of this variant's GGUF distribution.
    pub fn repository(self) -> &'static str {
        if self.is_v2() {
            "handy-computer/cohere-transcribe-2.0-gguf"
        } else {
            "handy-computer/cohere-transcribe-arabic-07-2026-gguf"
        }
    }

    /// Pinned repository revision: [`MODEL_REVISION`] or [`V2_MODEL_REVISION`].
    pub fn revision(self) -> &'static str {
        if self.is_v2() {
            V2_MODEL_REVISION
        } else {
            MODEL_REVISION
        }
    }

    /// Cache folder shared by every precision of this model.
    fn folder(self) -> &'static str {
        if self.is_v2() {
            "cohere-transcribe-2.0"
        } else {
            "cohere-transcribe-arabic-07-2026"
        }
    }

    /// Pinned size and SHA-256 for this variant at its [`Self::revision`].
    pub fn metadata(self) -> ModelMetadata {
        let (filename, sha256, size) = match self {
            Self::Bf16 => (
                "cohere-transcribe-arabic-07-2026-BF16.gguf",
                "4eade55ddc6ef7d9d1caeee0fa412d161212910c30ee2aa82d95725e0dfdf0a2",
                4_105_263_008,
            ),
            Self::F16 => (
                "cohere-transcribe-arabic-07-2026-F16.gguf",
                "c8a37345c10d1cb3b85d7d1779905e63051f39694bd6fdd5002d9434c09226fc",
                4_106_644_896,
            ),
            Self::Q8 => (
                "cohere-transcribe-arabic-07-2026-Q8_0.gguf",
                "910de5c9c57f9fd8a280e1701f9cd96f63768878c1ca9e4ecf23638a5e0fef16",
                2_410_655_136,
            ),
            Self::Q6K => (
                "cohere-transcribe-arabic-07-2026-Q6_K.gguf",
                "f0fc615d27da3236166cd68cf9968c3be7d257b953bbba3b2e10e5d9f3fd1ff4",
                1_972_524_448,
            ),
            Self::Q5KM => (
                "cohere-transcribe-arabic-07-2026-Q5_K_M.gguf",
                "55e61c9b047e36f0e084d367f6b0bfecc71a6a0527da6eea4f0c687f3584775f",
                1_770_270_112,
            ),
            Self::Q4KM => (
                "cohere-transcribe-arabic-07-2026-Q4_K_M.gguf",
                "4671080cd10ffc6166e1e1b36216f9b51e1455f170d55c59cff7b81332ad4621",
                1_558_162_848,
            ),
            Self::V2Bf16 => (
                "cohere-transcribe-2.0-BF16.gguf",
                "d8d3d340370814d4b1d0cf768cb3a7ea9aa47902b978f9108d413a1714e5cd96",
                4_343_263_616,
            ),
            Self::V2F16 => (
                "cohere-transcribe-2.0-F16.gguf",
                "f5a2c13d6c99ec4f86a9107c997b776bb025c934f4b517985b409b26e8bee3f2",
                4_343_263_616,
            ),
            Self::V2Q8 => (
                "cohere-transcribe-2.0-Q8_0.gguf",
                "5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca",
                2_352_361_856,
            ),
            Self::V2Q6K => (
                "cohere-transcribe-2.0-Q6_K.gguf",
                "917dce43b6fa76512bb33d1beb80b67e626e578b0fb7791639bf3de2ffb08f09",
                1_838_045_568,
            ),
            Self::V2Q5KM => (
                "cohere-transcribe-2.0-Q5_K_M.gguf",
                "dc4636fdfaee6f073eedc9f596277571b0d8ae978d5cb350aea1b68f9b1d6c72",
                1_660_023_168,
            ),
            Self::V2Q4KM => (
                "cohere-transcribe-2.0-Q4_K_M.gguf",
                "27ce7f9d9a69bf00353e8d69a17a4a79f070fad993a3e836ab76514589da8890",
                1_404_711_296,
            ),
        };
        ModelMetadata {
            filename,
            sha256,
            size,
        }
    }
}

impl fmt::Display for ModelVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for ModelVariant {
    type Err = CohereError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|variant| variant.name() == value)
            .ok_or_else(|| {
                CohereError::Config(format!(
                    "unknown Cohere variant {value:?}; expected {}",
                    Self::ALL.map(Self::name).join(", ")
                ))
            })
    }
}

/// A downloaded variant or a caller-supplied GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelSource {
    /// Download the pinned variant into the model cache on first use.
    Variant(ModelVariant),
    /// Use this file directly without downloading or copying it.
    Local(PathBuf),
}

impl Default for ModelSource {
    fn default() -> Self {
        Self::Variant(ModelVariant::default())
    }
}

impl fmt::Display for ModelSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Variant(variant) => variant.fmt(f),
            Self::Local(path) => path.display().fmt(f),
        }
    }
}

impl From<ModelVariant> for ModelSource {
    fn from(variant: ModelVariant) -> Self {
        Self::Variant(variant)
    }
}

impl From<PathBuf> for ModelSource {
    fn from(path: PathBuf) -> Self {
        Self::Local(path)
    }
}

impl From<&Path> for ModelSource {
    fn from(path: &Path) -> Self {
        Self::Local(path.to_owned())
    }
}

impl From<&str> for ModelSource {
    fn from(value: &str) -> Self {
        value
            .parse::<ModelVariant>()
            .map_or_else(|_| Self::Local(value.into()), Self::Variant)
    }
}

impl From<String> for ModelSource {
    fn from(value: String) -> Self {
        Self::from(value.as_str())
    }
}

impl ModelSource {
    /// Resolves a local path or downloads and verifies a variant.
    ///
    /// `model_dir` overrides the platform model cache directory. The callback receives byte
    /// counts while downloading and should return promptly. An existing final file with the
    /// expected size is reused without hashing; only downloads are SHA-256 verified.
    pub async fn resolve(
        &self,
        model_dir: Option<&Path>,
        progress: &(dyn Fn(DownloadProgress) + Send + Sync),
    ) -> Result<PathBuf, CohereError> {
        match self {
            Self::Local(path) => Ok(path.clone()),
            Self::Variant(variant) => {
                let folder = model_folder(model_dir, variant.folder())?;
                let base_url = hugging_face(variant.repository(), variant.revision());
                Ok(download(&folder, variant.metadata(), &base_url, progress).await?)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_are_exact_and_pinned() {
        assert_eq!(ModelVariant::default(), ModelVariant::Q8);
        for variant in ModelVariant::ALL {
            assert_eq!(variant.name().parse::<ModelVariant>().unwrap(), variant);
            let metadata = variant.metadata();
            assert_eq!(Path::new(metadata.filename).extension().unwrap(), "gguf");
            assert_eq!(metadata.sha256.len(), 64);
            assert!(metadata.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(metadata.size > 1_000_000_000);
        }
        assert!("q3".parse::<ModelVariant>().is_err());
        assert!("v2".parse::<ModelVariant>().is_err());
        let v2: Vec<_> = ModelVariant::ALL
            .into_iter()
            .filter(|v| v.is_v2())
            .collect();
        assert_eq!(v2.len(), 6);
        for variant in ModelVariant::ALL {
            assert_eq!(variant.is_v2(), variant.name().starts_with("v2-"));
            assert_eq!(
                variant.is_v2(),
                variant
                    .metadata()
                    .filename
                    .starts_with("cohere-transcribe-2.0-")
            );
        }
    }
}
