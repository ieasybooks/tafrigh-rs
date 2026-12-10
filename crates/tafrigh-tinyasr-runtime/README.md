# tafrigh-tinyasr-runtime

[TinyASR](https://github.com/dkaraush/tinyasr), a small speech recognition library with no dependencies, for tafrigh's optional TinyASR backend. TinyASR is not published on crates.io, so this package carries an unchanged copy of its Rust source. It is a downstream package, not an official TinyASR release. The Rust library keeps the `tinyasr` name, so code uses the upstream API. Switch to an official crate if one is published.

TinyASR and its model files are licensed under the GNU General Public License v3.0 or later (`LICENSE`), and so is this package. Anything you distribute with it must be GPL-compatible. tafrigh's release archives don't include it.

`upstream.json` records the source commit and the SHA-256 of every copied file. `src/` and `LICENSE` are byte-for-byte copies; only `Cargo.toml`, this README and `rustfmt.toml` (which keeps rustfmt off the copied source) are local. To update, run `mise exec -- uv run --no-project --python 3.12 scripts/update-tinyasr.py COMMIT` from the repository root. It copies the source and pins the same commit's model files in `tafrigh-tinyasr`; add `--check` to verify the current copy instead. Review the diff and compare a few transcripts with the previous version before submitting.
