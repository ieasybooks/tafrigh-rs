//! Transcript formats and writing.

mod compact;
mod format;
mod layout;
mod sample;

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
        !outputs.is_empty() && outputs.iter().all(|path| path.is_file())
    }

    /// Writes every format for `id` into `dir`, each file atomically.
    pub fn write(&self, dir: &Path, id: &str, segments: &[Segment]) -> Result<Written> {
        std::fs::create_dir_all(dir)
            .map_err(|err| Error::io(format!("creating {}", dir.display()), err))?;
        let compacted = compact(segments, self.min_words);
        let mut files = Vec::new();
        for (path, format, uncompacted) in self.targets(dir, id) {
            let content = if uncompacted { segments } else { &compacted };
            write_atomic(&path, |out| format.write(content, out))?;
            files.push(path);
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
