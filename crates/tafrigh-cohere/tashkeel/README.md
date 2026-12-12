# NAMAA Tashkeel 3 conversion tables

The [full](https://huggingface.co/NAMAA-Space/Cohere-Speech-Tashkeel-3) and [Nano](https://huggingface.co/NAMAA-Space/Cohere-Speech-Tashkeel-3-Nano) checkpoints use Safetensors. The native runtime expects GGUF. The pinned SHA-256 of each source fixes the tensor offsets, so tafrigh can write a GGUF in one pass over the output without a Python runtime or a second model download.

The tables contain no trained weights. They use the Apache-2.0 tokenizer, configuration and audio preprocessing constants from Cohere's Transcribe 2.0 models as packaged by handy-computer ([full](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf), [Nano](https://huggingface.co/handy-computer/cohere-transcribe-2.0-nano-gguf)). The [license](../tests/fixtures/LICENSE-APACHE-2.0) applies to those assets. The generator changes the model identity, supported languages, prompt and generation limit for NAMAA direct mode.

`tokenizer.gz` contains the shared tokenizer and alignment vocabulary. Each size-specific gzip file starts with three little-endian u32 values giving the GGUF prefix length, padded tensor directory length and copy count. The prefix and directory follow. Insert the decompressed tokenizer between them. Each copy has a little-endian u64 source offset, a u32 byte length and one byte indicating whether to widen BF16 to F32. Pad tensors to 32 bytes. The remaining bytes contain the mel filter bank and Hann window.

## Regeneration

Only maintainers updating a checkpoint need this step. Use [transcribe.cpp at the bundled commit](https://github.com/handy-computer/transcribe.cpp/tree/fcdf11ce393741db1bf7a84c9d3b6d74c6684866) with the dependencies of its `scripts/convert-cohere_v2.py` and gguf-py 0.19.0. Supply both pinned BF16 GGUF files and both NAMAA snapshot directories with their configs, tokenizer and `model.safetensors`. The revisions are in [model.rs](../src/model.rs).

```sh
python generate.py /path/to/transcribe.cpp cohere-transcribe-2.0-BF16.gguf cohere-transcribe-2.0-nano-BF16.gguf /path/to/Cohere-Speech-Tashkeel-3 /path/to/Cohere-Speech-Tashkeel-3-Nano
```

When changing a source or table, update the corresponding size and hash in [tashkeel.rs](../src/tashkeel.rs) and use a new cache filename if an existing GGUF of the same size would be stale. Set `TAFRIGH_TEST_TASHKEEL_MODEL` and `TAFRIGH_TEST_TASHKEEL_NANO_MODEL` to the converted GGUF paths to run the real-model tests with `cargo test --package tafrigh-cohere --test real_model -- --test-threads=1`. Add `--features cuda` before the test arguments for an NVIDIA GPU.
