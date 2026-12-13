//! Transcript formats and writing.

mod compact;
mod format;
mod layout;
mod sample;

use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use compact::compact;
pub use format::{BuiltinFormat, Format};
pub use layout::OutputMode;
pub(crate) use layout::{Layout, Target, unique_name};
pub(crate) use sample::{SampleReservoir, SampleRow, write_sample};

use crate::{Error, Result, Segment};

/// Writes an item's transcripts, one file per format.
#[derive(Debug, Clone)]
pub struct OutputWriter {
    formats: Vec<Arc<dyn Format>>,
    min_words: usize,
    keep_uncompacted: bool,
}

/// Result of [`OutputWriter::write`].
#[derive(Debug, Clone, PartialEq)]
pub struct Written {
    /// Files written, in format order.
    pub files: Vec<PathBuf>,
    /// The segments after compaction, as written to the main files.
    pub segments: Vec<Segment>,
}

impl Default for OutputWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl OutputWriter {
    /// All segment-level built-in formats ([`BuiltinFormat::SEGMENT_LEVEL`]), compaction to at
    /// least one word per segment.
    pub fn new() -> Self {
        Self {
            formats: BuiltinFormat::SEGMENT_LEVEL
                .into_iter()
                .map(Into::into)
                .collect(),
            min_words: 1,
            keep_uncompacted: false,
        }
    }

    /// Formats to write, replacing the defaults: [`BuiltinFormat`]s, or your own [`Format`]s
    /// as `Arc<dyn Format>`.
    #[must_use]
    pub fn formats<F: Into<Arc<dyn Format>>>(
        mut self,
        formats: impl IntoIterator<Item = F>,
    ) -> Self {
        self.formats = formats.into_iter().map(Into::into).collect();
        self
    }

    /// Segments with fewer words are merged into the following ones. `0` disables compaction.
    #[must_use]
    pub fn min_words(mut self, min_words: usize) -> Self {
        self.min_words = min_words;
        self
    }

    /// Also write `<id>.uncompacted.<ext>` files when compaction is enabled.
    #[must_use]
    pub fn keep_uncompacted(mut self, keep: bool) -> Self {
        self.keep_uncompacted = keep;
        self
    }

    /// Whether any configured format needs word timings.
    pub fn needs_words(&self) -> bool {
        self.formats.iter().any(|format| format.needs_words())
    }

    /// Every file [`write`](Self::write) produces for `id` in `dir`.
    pub fn outputs(&self, dir: &Path, id: &str) -> Vec<PathBuf> {
        self.targets(dir, id).map(|(path, _, _)| path).collect()
    }

    /// True when all outputs for `id` already exist in `dir`.
    pub fn exists(&self, dir: &Path, id: &str) -> bool {
        let outputs = self.outputs(dir, id);
        !outputs.is_empty()
            && outputs
                .iter()
                .all(|path| path.is_file() && matches!(incomplete(path).try_exists(), Ok(false)))
    }

    /// Writes every format for `id` into `dir`, each file atomically.
    pub fn write(&self, dir: &Path, id: &str, segments: &[Segment]) -> Result<Written> {
        self.write_result(dir, id, segments, true)
    }
    pub(crate) fn write_result(
        &self,
        dir: &Path,
        id: &str,
        segments: &[Segment],
        complete: bool,
    ) -> Result<Written> {
        std::fs::create_dir_all(dir)
            .map_err(|err| Error::io(format!("creating {}", dir.display()), err))?;
        let compacted = compact(segments, self.min_words);
        let files = self.outputs(dir, id);
        // Preserve the requested writes, but create and remove each marker only once.
        let markers: BTreeSet<_> = files.iter().map(|path| incomplete(path)).collect();
        for marker in &markers {
            write_atomic(marker, |_| Ok(()))?;
        }
        let mut staged = Vec::new();
        for (path, format, uncompacted) in self.targets(dir, id) {
            let content = if uncompacted { segments } else { &compacted };
            staged.push(stage(&path, |out| format.write(content, out))?);
        }
        for (temp, path) in staged.into_iter().zip(&files) {
            temp.persist(path)
                .map_err(|e| Error::io(format!("writing {}", path.display()), e.error))?;
        }
        if complete {
            for marker in markers {
                std::fs::remove_file(&marker)
                    .map_err(|e| Error::io(format!("finishing {}", marker.display()), e))?;
            }
        }
        Ok(Written {
            files,
            segments: compacted,
        })
    }

    /// `(path, format, uncompacted)` for every file written for `id` in `dir`.
    fn targets<'a>(
        &'a self,
        dir: &'a Path,
        id: &'a str,
    ) -> impl Iterator<Item = (PathBuf, &'a Arc<dyn Format>, bool)> + 'a {
        let uncompacted = self.keep_uncompacted && self.min_words > 0;
        self.formats.iter().flat_map(move |format| {
            let main = (
                dir.join(format!("{id}.{}", format.extension())),
                format,
                false,
            );
            let extra = uncompacted.then(|| {
                (
                    dir.join(format!("{id}.uncompacted.{}", format.extension())),
                    format,
                    true,
                )
            });
            std::iter::once(main).chain(extra)
        })
    }
}

// Keep the marker name short even for targets near the filesystem name limit.
fn incomplete(path: &Path) -> PathBuf {
    use std::fmt::Write as _;
    let mut name = String::from(".tafrigh-");
    for byte in Sha256::digest(path.file_name().unwrap_or_default().as_encoded_bytes()) {
        write!(name, "{byte:02x}").expect("string");
    }
    name.push_str(".incomplete");
    path.with_file_name(name)
}

fn stage(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> Result<tempfile::NamedTempFile> {
    let create = || -> std::io::Result<_> {
        let mut file = tempfile::NamedTempFile::new_in(path.parent().unwrap_or(Path::new(".")))?;
        let mut out = std::io::BufWriter::new(file.as_file_mut());
        write(&mut out)?;
        out.into_inner()
            .map_err(std::io::IntoInnerError::into_error)?
            .sync_all()?;
        Ok(file)
    };
    create().map_err(|e| Error::io(format!("writing {}", path.display()), e))
}

pub(crate) fn write_atomic(
    path: &Path,
    write: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> Result<()> {
    stage(path, write)?
        .persist(path)
        .map_err(|e| Error::io(format!("writing {}", path.display()), e.error))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_update_requires_retry() {
        #[derive(Debug)]
        struct Broken;
        impl Format for Broken {
            fn extension(&self) -> &'static str {
                "srt"
            }
            fn write(&self, _: &[Segment], _: &mut dyn Write) -> std::io::Result<()> {
                Err(std::io::Error::other("disk full"))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path();
        let ok = OutputWriter::new().formats([BuiltinFormat::Txt, BuiltinFormat::Srt]);
        ok.write(path, "talk", &[Segment::new(0., 1., "old")])
            .unwrap();
        let broken: Arc<dyn Format> = Arc::new(Broken);
        let writer = OutputWriter::new().formats([BuiltinFormat::Txt.into(), broken]);
        assert!(
            writer
                .write(path, "talk", &[Segment::new(0., 1., "new")])
                .is_err()
        );
        assert!(!ok.exists(path, "talk"));
        assert_eq!(
            std::fs::read_to_string(path.join("talk.txt")).unwrap(),
            "old\n"
        );
        ok.write(path, "talk", &[Segment::new(0., 1., "new")])
            .unwrap();
        assert!(ok.exists(path, "talk"));
    }

    #[test]
    fn preserve_foreign_temporary_file() {
        let dir = tempfile::tempdir().unwrap();
        let draft = dir.path().join("x.txt.tmp");
        std::fs::write(&draft, "draft").unwrap();
        OutputWriter::new()
            .formats([BuiltinFormat::Txt])
            .write(dir.path(), "x", &[Segment::new(0., 1., "new")])
            .unwrap();
        assert_eq!(std::fs::read_to_string(draft).unwrap(), "draft");
    }

    #[test]
    fn writes_every_target_atomically() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path().join("out");
        let writer = OutputWriter::new()
            .formats([BuiltinFormat::Txt])
            .min_words(2)
            .keep_uncompacted(true);
        let segments = [
            Segment::new(0.0, 1.0, "one"),
            Segment::new(1.0, 2.0, "two words"),
        ];
        assert!(!writer.exists(&dir, "x"));

        let written = writer.write(&dir, "x", &segments).unwrap();
        assert_eq!(
            written.files,
            [dir.join("x.txt"), dir.join("x.uncompacted.txt")]
        );
        assert_eq!(written.segments, [Segment::new(0.0, 2.0, "one two words")]);
        assert_eq!(
            std::fs::read_to_string(dir.join("x.txt")).unwrap(),
            "one two words\n"
        );
        assert_eq!(
            std::fs::read_to_string(dir.join("x.uncompacted.txt")).unwrap(),
            "one\ntwo words\n"
        );
        assert!(writer.exists(&dir, "x"));
        assert!(!dir.join("x.txt.tmp").exists());
    }
}
