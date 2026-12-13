//! Convert the two pinned NAMAA Safetensors files into the runtime's GGUF format.
//! See ../tashkeel/generate.py for the tensor mapping and table format.

use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use flate2::read::GzDecoder;
use tafrigh::models::{
    CacheAccess, CacheEntry, DownloadProgress, ModelMetadata, download, file_sha256,
};

use crate::CohereError;

const TOKENIZER: &[u8] = include_bytes!("../tashkeel/tokenizer.gz");

pub(crate) struct Layout {
    pub(crate) source: ModelMetadata,
    filename: &'static str,
    size: u64,
    sha256: &'static str,
    table: &'static [u8],
}

pub(crate) const FULL: Layout = Layout {
    source: ModelMetadata {
        filename: "model.safetensors",
        sha256: "e57603d5e54a6b6ad7cb098d0f32910bf53dadbee1ee8549a7572b00caaaed14",
        size: 4_337_250_956,
    },
    filename: "cohere-speech-tashkeel-3-BF16.gguf",
    size: 4_343_263_360,
    sha256: "b6b0d60791314da80a240da14feaa37aa03043bf71e7af4627224386f4f111c9",
    table: include_bytes!("../tashkeel/full.gz"),
};

pub(crate) const NANO: Layout = Layout {
    source: ModelMetadata {
        filename: "model.safetensors",
        sha256: "bafcd3b850539ca8432de7768bc87830dbf1eb15e1e82fc42133fbff2adfe20c",
        size: 938_983_204,
    },
    filename: "cohere-speech-tashkeel-3-nano-BF16.gguf",
    size: 941_902_624,
    sha256: "35e773b36d8da38d10abd8078b297ab6b8f874870fbff12bb53c0bf23d87364c",
    table: include_bytes!("../tashkeel/nano.gz"),
};

pub(crate) async fn resolve(
    layout: &'static Layout,
    folder: &Path,
    base_url: &str,
    progress: &(dyn Fn(DownloadProgress) + Send + Sync),
) -> Result<PathBuf, CohereError> {
    let revision = format!("{}#{}", base_url, layout.source.sha256);
    let entry = CacheEntry {
        file: ModelMetadata {
            filename: layout.filename,
            size: layout.size,
            sha256: layout.sha256,
        },
        source: revision,
        conversion: Some("namaa-gguf-v1"),
    };
    let publisher = match entry.acquire(folder).await? {
        CacheAccess::Hit(path) => return Ok(path),
        CacheAccess::Miss(writer) => writer,
    };
    // A private staging directory ensures we only use freshly verified source bytes
    // and never remove an existing user file. Only the GGUF survives conversion.
    let staging = tempfile::tempdir_in(folder)?;
    let source = download(staging.path(), layout.source, base_url, progress).await?;
    tracing::info!(file = layout.filename, "converting NAMAA weights to GGUF");
    tokio::task::spawn_blocking(move || {
        let output = staging.path().join(layout.filename);
        let mut writer = BufWriter::new(File::create(&output)?);
        convert(layout, &mut File::open(source)?, &mut writer)?;
        writer.flush()?;
        drop(writer);
        if output.metadata()?.len() != layout.size {
            return Err(io::Error::other("incorrect Tashkeel GGUF size").into());
        }
        if file_sha256(&output)? != layout.sha256 {
            return Err(io::Error::other("incorrect Tashkeel GGUF digest").into());
        }
        Ok(publisher.publish(&output)?)
    })
    .await?
}

fn read_bytes<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut bytes = [0; N];
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn convert(
    layout: &Layout,
    source: &mut (impl Read + Seek),
    output: &mut impl Write,
) -> io::Result<()> {
    let mut table = GzDecoder::new(layout.table);
    let prefix = u32::from_le_bytes(read_bytes(&mut table)?);
    let directory = u32::from_le_bytes(read_bytes(&mut table)?);
    let count = u32::from_le_bytes(read_bytes(&mut table)?);
    io::copy(&mut table.by_ref().take(prefix.into()), output)?;
    io::copy(&mut GzDecoder::new(TOKENIZER), output)?;
    io::copy(&mut table.by_ref().take(directory.into()), output)?;

    // The source SHA-256 fixes the exact byte ranges. Copy tensors in GGUF order,
    // widening BF16 norms, biases and convolution kernels to F32 without rounding.
    for _ in 0..count {
        let offset = u64::from_le_bytes(read_bytes(&mut table)?);
        let length = u32::from_le_bytes(read_bytes(&mut table)?);
        let [expand] = read_bytes(&mut table)?;
        source.seek(SeekFrom::Start(offset))?;
        copy_tensor(source, output, length, expand != 0)?;
    }
    // The final two tensors are deterministic mel filters and a Hann window.
    io::copy(&mut table, output)?;
    Ok(())
}

fn copy_tensor(
    source: &mut impl Read,
    output: &mut impl Write,
    length: u32,
    expand: bool,
) -> io::Result<()> {
    let len = u64::from(length);
    let written = if expand {
        let mut buffer = vec![0; length as usize];
        source.read_exact(&mut buffer)?;
        for &[low, high] in buffer.as_chunks::<2>().0 {
            output.write_all(&[0, 0, low, high])?;
        }
        len * 2
    } else {
        if io::copy(&mut source.take(len), output)? != len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        len
    };
    let padding = written.next_multiple_of(32) - written;
    output.write_all(&[0; 32][..padding as usize])
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;
    use crate::ModelVariant;

    #[test]
    fn tensor_copy_preserves_bits_and_aligns_the_next_tensor() {
        let source = [0x80, 0x3f, 0x01, 0x80];
        for (expand, expected) in [
            (false, &source[..]),
            (true, &[0, 0, 0x80, 0x3f, 0, 0, 0x01, 0x80][..]),
        ] {
            let mut result = Vec::new();
            copy_tensor(&mut &source[..], &mut result, 4, expand).unwrap();
            assert_eq!(result.len(), 32);
            assert_eq!(&result[..expected.len()], expected);
            assert!(result[expected.len()..].iter().all(|&b| b == 0));
            let error = copy_tensor(&mut &source[..], &mut result, 6, expand).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
        }
    }

    #[test]
    fn tables_select_the_right_gguf_variant_and_cover_the_pinned_source() {
        for (layout, variant, count) in [
            (FULL, ModelVariant::V2TashkeelBf16, 1777),
            (NANO, ModelVariant::V2NanoTashkeelBf16, 913),
        ] {
            let mut header = Vec::new();
            let error = convert(&layout, &mut Cursor::new([]), &mut header).unwrap_err();
            assert_eq!(error.kind(), io::ErrorKind::UnexpectedEof);
            assert_eq!(&header[..8], b"GGUF\x03\0\0\0");
            assert_eq!(header.len() % 32, 0);
            let name = layout
                .filename
                .strip_suffix("-BF16.gguf")
                .unwrap()
                .as_bytes();
            assert!(header.windows(name.len()).any(|s| s == name));
            let mut table = GzDecoder::new(layout.table);
            let prefix = u32::from_le_bytes(read_bytes(&mut table).unwrap());
            let directory = u32::from_le_bytes(read_bytes(&mut table).unwrap());
            assert_eq!(u32::from_le_bytes(read_bytes(&mut table).unwrap()), count);
            io::copy(
                &mut table.by_ref().take(u64::from(prefix + directory)),
                &mut io::sink(),
            )
            .unwrap();
            let mut size = header.len() as u64;
            let mut ranges = Vec::new();
            for _ in 0..count {
                let start = u64::from_le_bytes(read_bytes(&mut table).unwrap());
                let len = u64::from(u32::from_le_bytes(read_bytes(&mut table).unwrap()));
                let [expand] = read_bytes(&mut table).unwrap();
                assert!(expand <= 1 && len.is_multiple_of(2));
                ranges.push(start..start + len);
                size += (len << expand).next_multiple_of(32);
            }
            ranges.sort_by_key(|r| r.start);
            assert!(ranges.windows(2).all(|r| r[0].end == r[1].start));
            assert_eq!(ranges.last().unwrap().end, variant.metadata().size);
            size += io::copy(&mut table, &mut io::sink()).unwrap();
            assert_eq!(size, layout.size);
        }
    }

    #[tokio::test]
    async fn cached_gguf_needs_no_download_or_safetensors() {
        // A tiny verified artifact keeps the test independent of the caller's
        // verification policy without allocating actual model weights.
        const SMALL: Layout = Layout {
            size: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ..NANO
        };
        let directory = tempfile::tempdir().unwrap();
        let folder = directory.path().join("cohere-speech-tashkeel-3-nano");
        std::fs::create_dir(&folder).unwrap();
        let cached = folder.join(SMALL.filename);
        std::fs::write(&cached, b"abc").unwrap();
        let path = resolve(&SMALL, &folder, "offline", &|_| {
            panic!("unexpected download")
        })
        .await
        .unwrap();
        assert_eq!(path, cached);
    }
}
