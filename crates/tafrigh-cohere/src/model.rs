use std::fmt;
use std::path::{Path, PathBuf};
use std::str::FromStr;

pub use tafrigh::models::{DownloadProgress, ModelMetadata};
use tafrigh::models::{download, hugging_face, model_folder};

use crate::{CohereError, tashkeel};

/// Immutable revision of the official transcribe.cpp GGUF distribution of Cohere Transcribe
/// Arabic 07-2026 (V1).
pub const MODEL_REVISION: &str = "11a54d6895f94cce78d0ece142b8e552e7822539";
/// Immutable revision of the official transcribe.cpp GGUF distribution of Cohere Transcribe 2.0.
pub const V2_MODEL_REVISION: &str = "c5ee570b152bafdede71a08da15a10526d889209";
/// Immutable revision of the Cohere Transcribe 2.0 Nano GGUF distribution.
pub const V2_NANO_MODEL_REVISION: &str = "e964315c3683c5c767418452ccce0819f455ac11";
/// NAMAA's Cohere Speech Tashkeel 3 checkpoint.
pub const TASHKEEL_MODEL_REVISION: &str = "a705b758835af534ed92b571f6a57a12ebc08885";
/// NAMAA's Cohere Speech Tashkeel 3 Nano checkpoint.
pub const TASHKEEL_NANO_MODEL_REVISION: &str = "9db3733e3000b2fee2e6971f471c455cc86888a1";

struct Family {
    repository: &'static str,
    revision: &'static str,
    /// Cache folder shared by every precision of this model.
    folder: &'static str,
    v2: bool,
}

enum Weights {
    Gguf(ModelMetadata),
    Tashkeel(&'static tashkeel::Layout),
}

struct Distribution {
    family: &'static Family,
    weights: Weights,
}

impl Family {
    fn gguf(
        &'static self,
        filename: &'static str,
        sha256: &'static str,
        size: u64,
    ) -> Distribution {
        Distribution {
            family: self,
            weights: Weights::Gguf(ModelMetadata {
                filename,
                sha256,
                size,
            }),
        }
    }

    fn tashkeel(&'static self, layout: &'static tashkeel::Layout) -> Distribution {
        Distribution {
            family: self,
            weights: Weights::Tashkeel(layout),
        }
    }
}

const V1: Family = Family {
    repository: "handy-computer/cohere-transcribe-arabic-07-2026-gguf",
    revision: MODEL_REVISION,
    folder: "cohere-transcribe-arabic-07-2026",
    v2: false,
};

const V2: Family = Family {
    repository: "handy-computer/cohere-transcribe-2.0-gguf",
    revision: V2_MODEL_REVISION,
    folder: "cohere-transcribe-2.0",
    v2: true,
};

const V2_NANO: Family = Family {
    repository: "handy-computer/cohere-transcribe-2.0-nano-gguf",
    revision: V2_NANO_MODEL_REVISION,
    folder: "cohere-transcribe-2.0-nano",
    v2: true,
};

const TASHKEEL: Family = Family {
    repository: "NAMAA-Space/Cohere-Speech-Tashkeel-3",
    revision: TASHKEEL_MODEL_REVISION,
    folder: "cohere-speech-tashkeel-3",
    v2: true,
};

const TASHKEEL_NANO: Family = Family {
    repository: "NAMAA-Space/Cohere-Speech-Tashkeel-3-Nano",
    revision: TASHKEEL_NANO_MODEL_REVISION,
    folder: "cohere-speech-tashkeel-3-nano",
    v2: true,
};

/// Cohere Transcribe V1, V2 and Nano in six precisions, and NAMAA's Arabic fine-tunes in BF16.
/// V1 `Q8_0` is the default.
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
    /// V2, mixed four-bit K quantization.
    V2Q4KM,
    /// V2 Nano, brain floating point, 16-bit weights.
    V2NanoBf16,
    /// V2 Nano, half-precision floating point weights.
    V2NanoF16,
    /// V2 Nano, eight-bit quantization.
    V2NanoQ8,
    /// V2 Nano, six-bit K quantization.
    V2NanoQ6K,
    /// V2 Nano, mixed five-bit K quantization.
    V2NanoQ5KM,
    /// V2 Nano, mixed four-bit K quantization.
    V2NanoQ4KM,
    /// NAMAA Cohere Speech Tashkeel 3, direct Arabic transcription with diacritics.
    V2TashkeelBf16,
    /// NAMAA Cohere Speech Tashkeel 3 Nano, direct Arabic transcription with diacritics.
    V2NanoTashkeelBf16,
}

impl ModelVariant {
    /// All supported variants in decreasing precision order within each family.
    pub const ALL: [Self; 20] = [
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
        Self::V2NanoBf16,
        Self::V2NanoF16,
        Self::V2NanoQ8,
        Self::V2NanoQ6K,
        Self::V2NanoQ5KM,
        Self::V2NanoQ4KM,
        Self::V2TashkeelBf16,
        Self::V2NanoTashkeelBf16,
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
            Self::V2NanoBf16 => "v2-nano-bf16",
            Self::V2NanoF16 => "v2-nano-f16",
            Self::V2NanoQ8 => "v2-nano-q8_0",
            Self::V2NanoQ6K => "v2-nano-q6_k",
            Self::V2NanoQ5KM => "v2-nano-q5_k_m",
            Self::V2NanoQ4KM => "v2-nano-q4_k_m",
            Self::V2TashkeelBf16 => "v2-tashkeel-bf16",
            Self::V2NanoTashkeelBf16 => "v2-nano-tashkeel-bf16",
        }
    }

    /// Whether this uses the Cohere Transcribe 2.0 architecture, including Nano.
    pub fn is_v2(self) -> bool {
        self.distribution().family.v2
    }

    /// Whether this variant generates Arabic text with diacritics in one pass.
    pub fn is_tashkeel(self) -> bool {
        matches!(self.distribution().weights, Weights::Tashkeel(_))
    }

    /// Hugging Face repository of this variant's weights.
    pub fn repository(self) -> &'static str {
        self.distribution().family.repository
    }

    /// Pinned repository revision for this model.
    pub fn revision(self) -> &'static str {
        self.distribution().family.revision
    }

    /// Pinned download size and SHA-256 at [`Self::revision`]. Tashkeel downloads
    /// Safetensors and converts to GGUF once, during [`ModelSource::resolve`].
    pub fn metadata(self) -> ModelMetadata {
        match self.distribution().weights {
            Weights::Gguf(metadata) => metadata,
            Weights::Tashkeel(layout) => layout.source,
        }
    }

    fn distribution(self) -> Distribution {
        match self {
            Self::Bf16 => V1.gguf(
                "cohere-transcribe-arabic-07-2026-BF16.gguf",
                "4eade55ddc6ef7d9d1caeee0fa412d161212910c30ee2aa82d95725e0dfdf0a2",
                4_105_263_008,
            ),
            Self::F16 => V1.gguf(
                "cohere-transcribe-arabic-07-2026-F16.gguf",
                "c8a37345c10d1cb3b85d7d1779905e63051f39694bd6fdd5002d9434c09226fc",
                4_106_644_896,
            ),
            Self::Q8 => V1.gguf(
                "cohere-transcribe-arabic-07-2026-Q8_0.gguf",
                "910de5c9c57f9fd8a280e1701f9cd96f63768878c1ca9e4ecf23638a5e0fef16",
                2_410_655_136,
            ),
            Self::Q6K => V1.gguf(
                "cohere-transcribe-arabic-07-2026-Q6_K.gguf",
                "f0fc615d27da3236166cd68cf9968c3be7d257b953bbba3b2e10e5d9f3fd1ff4",
                1_972_524_448,
            ),
            Self::Q5KM => V1.gguf(
                "cohere-transcribe-arabic-07-2026-Q5_K_M.gguf",
                "55e61c9b047e36f0e084d367f6b0bfecc71a6a0527da6eea4f0c687f3584775f",
                1_770_270_112,
            ),
            Self::Q4KM => V1.gguf(
                "cohere-transcribe-arabic-07-2026-Q4_K_M.gguf",
                "4671080cd10ffc6166e1e1b36216f9b51e1455f170d55c59cff7b81332ad4621",
                1_558_162_848,
            ),
            Self::V2Bf16 => V2.gguf(
                "cohere-transcribe-2.0-BF16.gguf",
                "d8d3d340370814d4b1d0cf768cb3a7ea9aa47902b978f9108d413a1714e5cd96",
                4_343_263_616,
            ),
            Self::V2F16 => V2.gguf(
                "cohere-transcribe-2.0-F16.gguf",
                "f5a2c13d6c99ec4f86a9107c997b776bb025c934f4b517985b409b26e8bee3f2",
                4_343_263_616,
            ),
            Self::V2Q8 => V2.gguf(
                "cohere-transcribe-2.0-Q8_0.gguf",
                "5541edf296d1c2eac72aa299d653ad750dc1161c8986e1a3df560c3f1507d9ca",
                2_352_361_856,
            ),
            Self::V2Q6K => V2.gguf(
                "cohere-transcribe-2.0-Q6_K.gguf",
                "917dce43b6fa76512bb33d1beb80b67e626e578b0fb7791639bf3de2ffb08f09",
                1_838_045_568,
            ),
            Self::V2Q5KM => V2.gguf(
                "cohere-transcribe-2.0-Q5_K_M.gguf",
                "dc4636fdfaee6f073eedc9f596277571b0d8ae978d5cb350aea1b68f9b1d6c72",
                1_660_023_168,
            ),
            Self::V2Q4KM => V2.gguf(
                "cohere-transcribe-2.0-Q4_K_M.gguf",
                "27ce7f9d9a69bf00353e8d69a17a4a79f070fad993a3e836ab76514589da8890",
                1_404_711_296,
            ),
            Self::V2NanoBf16 => V2_NANO.gguf(
                "cohere-transcribe-2.0-nano-BF16.gguf",
                "990033e5cfc4c819748a7e639e7febd901fa07e29708828a89d638411eb814c8",
                941_902_880,
            ),
            Self::V2NanoF16 => V2_NANO.gguf(
                "cohere-transcribe-2.0-nano-F16.gguf",
                "05349ae07c7278173f733ee443a6f8e094e13ed2172c63ff4ec7e652696011aa",
                941_902_880,
            ),
            Self::V2NanoQ8 => V2_NANO.gguf(
                "cohere-transcribe-2.0-nano-Q8_0.gguf",
                "2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89",
                527_797_280,
            ),
            Self::V2NanoQ6K => V2_NANO.gguf(
                "cohere-transcribe-2.0-nano-Q6_K.gguf",
                "367ab6e7dabc0e9c439281fa65565fc47a81080bb8c7cbaafd754d6e8fd2ffaf",
                420_820_000,
            ),
            Self::V2NanoQ5KM => V2_NANO.gguf(
                "cohere-transcribe-2.0-nano-Q5_K_M.gguf",
                "b4777c482d026ef4f9b9df26692e41abf0a214cf4324ebbee86756e97c16286f",
                385_788_960,
            ),
            Self::V2NanoQ4KM => V2_NANO.gguf(
                "cohere-transcribe-2.0-nano-Q4_K_M.gguf",
                "96685bb54510d43e6cd7c729d02931a232466721cc4de3cec5d5d4f3438bcf81",
                334_728_224,
            ),
            Self::V2TashkeelBf16 => TASHKEEL.tashkeel(&tashkeel::FULL),
            Self::V2NanoTashkeelBf16 => TASHKEEL_NANO.tashkeel(&tashkeel::NANO),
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
    /// Resolves a local path, or downloads a variant as [`tafrigh::models::download`] does.
    /// `model_dir` overrides the platform model cache directory.
    pub async fn resolve(
        &self,
        model_dir: Option<&Path>,
        progress: &(dyn Fn(DownloadProgress) + Send + Sync),
    ) -> Result<PathBuf, CohereError> {
        match self {
            Self::Local(path) => Ok(path.clone()),
            Self::Variant(variant) => {
                let Distribution { family, weights } = variant.distribution();
                let folder = model_folder(model_dir, family.folder)?;
                let base_url = hugging_face(family.repository, family.revision);
                match weights {
                    Weights::Gguf(metadata) => {
                        Ok(download(&folder, metadata, &base_url, progress).await?)
                    }
                    Weights::Tashkeel(layout) => {
                        tashkeel::resolve(layout, &folder, &base_url, progress).await
                    }
                }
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
            if variant.is_tashkeel() {
                assert_eq!(metadata.filename, "model.safetensors");
            } else {
                assert_eq!(Path::new(metadata.filename).extension().unwrap(), "gguf");
            }
            assert_eq!(metadata.sha256.len(), 64);
            assert!(metadata.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            if variant.name().starts_with("v2-nano-") {
                assert!((300_000_000..1_000_000_000).contains(&metadata.size));
            } else {
                assert!(metadata.size > 1_000_000_000);
            }
        }
        assert!("q3".parse::<ModelVariant>().is_err());
        assert!("v2".parse::<ModelVariant>().is_err());
        assert!("v2-nano".parse::<ModelVariant>().is_err());
        assert_eq!(ModelVariant::ALL.iter().filter(|v| v.is_v2()).count(), 14);
        for variant in ModelVariant::ALL {
            assert_eq!(variant.is_v2(), variant.name().starts_with("v2-"));
            assert_eq!(
                variant.is_v2() && !variant.is_tashkeel(),
                variant
                    .metadata()
                    .filename
                    .starts_with("cohere-transcribe-2.0-")
            );
        }
    }

    #[test]
    fn tashkeel_variants_use_distinct_namaa_checkpoints() {
        for (name, suffix, revision) in [
            ("v2-tashkeel-bf16", "", TASHKEEL_MODEL_REVISION),
            (
                "v2-nano-tashkeel-bf16",
                "-Nano",
                TASHKEEL_NANO_MODEL_REVISION,
            ),
        ] {
            let variant = name.parse::<ModelVariant>().unwrap();
            assert!(variant.is_v2() && variant.is_tashkeel());
            let model = format!("Cohere-Speech-Tashkeel-3{suffix}");
            assert_eq!(variant.repository(), format!("NAMAA-Space/{model}"));
            assert_eq!(variant.revision(), revision);
            assert_eq!(
                variant.distribution().family.folder,
                model.to_ascii_lowercase()
            );
        }
    }

    #[test]
    fn nano_variants_resolve_to_their_own_distribution() {
        for precision in ["bf16", "f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m"] {
            let name = format!("v2-nano-{precision}");
            let ModelSource::Variant(variant) = ModelSource::from(name) else {
                panic!("Nano model treated as a path");
            };
            assert!(variant.is_v2());
            assert_eq!(
                variant.repository(),
                "handy-computer/cohere-transcribe-2.0-nano-gguf"
            );
            assert_eq!(variant.revision(), V2_NANO_MODEL_REVISION);
            assert_eq!(
                variant.distribution().family.folder,
                "cohere-transcribe-2.0-nano"
            );
            assert_eq!(
                variant.metadata().filename,
                format!(
                    "cohere-transcribe-2.0-nano-{}.gguf",
                    precision.to_ascii_uppercase()
                )
            );
        }
    }
}
