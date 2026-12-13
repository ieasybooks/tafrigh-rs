"""Regenerate the weight-free conversion tables. See README.md in this directory."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import runpy
import struct

from gguf import GGMLQuantizationType as Type, GGUFReader, GGUFWriter


HERE = Path(__file__).parent
TOKENIZER = "tokenizer.ggml.precompiled_charsmap"


def verified(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")
    return path


def write(name, data):
    (HERE / name).write_bytes(gzip.compress(data, mtime=0))


def generate(converter, gguf, snapshot, name):
    """Use the pinned upstream tensor order and verify each NAMAA input slice."""
    model = GGUFReader(gguf)
    hp = converter["read_hparams"](snapshot)
    mapping = converter["tensor_map"](hp)
    with (snapshot / "model.safetensors").open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        tensors = json.loads(stream.read(size))
        start = stream.tell()

    # Keep the packed projections adjacent, just like the upstream converter.
    copies = bytearray()
    for tensor, (source, target, squeeze, shape) in zip(model.tensors[:-2], mapping, strict=True):
        if not source.startswith("aux_ctc."):
            source = "model." + source
        entry = tensors.pop(source)
        assert tensor.name == target and tuple(entry["shape"]) == shape, source
        assert tuple(reversed(tensor.shape)) == (shape[:-1] if squeeze else shape)
        assert tensor.tensor_type in (Type.BF16, Type.F32)
        expand = entry["dtype"] == "BF16" and tensor.tensor_type == Type.F32
        assert expand or entry["dtype"] == tensor.tensor_type.name
        begin, end = entry["data_offsets"]
        assert (end - begin) * (2 if expand else 1) == tensor.n_bytes
        copies += struct.pack("<QI?", start + begin, end - begin, expand)
    assert all(k == "__metadata__" or k.endswith(".num_batches_tracked") for k in tensors)
    assert [t.name for t in model.tensors[-2:]] == ["frontend.mel_filterbank", "frontend.window"]
    frontend = b"".join(t.data.tobytes() for t in model.tensors[-2:])

    # Preserve every architecture field, including double-precision epsilons.
    # The two large tokenizer and CTC vocabularies are identical between sizes.
    fields = model.fields
    tokenizer = model.data[fields[TOKENIZER].offset:model.tensors[0].field.offset].tobytes()
    vocab = json.loads((snapshot / "tokenizer.json").read_text())["model"]["vocab"]
    tokens = fields["tokenizer.ggml.tokens"].contents()
    assert tokens == sorted(vocab, key=vocab.get) and tokens[223] == "<|spltoken2|>"
    variant = "cohere-speech-tashkeel-3" + ("-nano" if name == "nano" else "")
    changes = {
        "stt.variant": variant,
        "general.name": "NAMAA " + variant.replace("-", " ").title(),
        "general.basename": "cohere-speech-tashkeel",
        "general.version": "3",
        "general.author": "NAMAA",
        "general.languages": ["ar"],
        "stt.capability.lang_detect": False,
        "stt.cohere_v2.prompt.languages": ["ar"],
        "stt.cohere_v2.prompt.language_token_ids": [vocab["<|ar|>"]],
        "stt.cohere_v2.prompt.template": fields["stt.cohere_v2.prompt.template"].contents() + ["<|spltoken2|>"],
        # Seven prompt tokens + NAMAA's maximum of 30 * 35 + 16 generated tokens.
        "stt.cohere_v2.generation.max_length": 1073,
    }
    writer = GGUFWriter(None, "cohere_v2")
    prefix = bytearray(model.data[:24])
    for key, field in fields.items():
        if key == TOKENIZER:
            break
        if key.startswith("GGUF."):
            continue
        if key in changes:
            prefix += b"".join(p.tobytes() for p in field.parts[:2])
            prefix += writer._pack_val(changes.pop(key), field.types[0], True, field.types[-1])
        else:
            prefix += b"".join(p.tobytes() for p in field.parts)
    assert not changes
    directory = b"".join(p.tobytes() for t in model.tensors for p in t.field.parts)
    directory += bytes(-(len(prefix) + len(tokenizer) + len(directory)) % 32)
    header = struct.pack("<III", len(prefix), len(directory), len(mapping))
    write(name + ".gz", header + prefix + directory + copies + frontend)
    output_size = len(prefix) + len(tokenizer) + len(directory) + sum(
        math.ceil(t.n_bytes / 32) * 32 for t in model.tensors
    )
    print(f"{name}: {len(mapping)} tensors, {output_size} GGUF bytes")
    return tokenizer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("transcribe_cpp", "v2", "nano", "tashkeel", "tashkeel_nano"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    convert = runpy.run_path(str(args.transcribe_cpp / "scripts/convert-cohere_v2.py"))
    verified(args.tashkeel / "model.safetensors", "e57603d5e54a6b6ad7cb098d0f32910bf53dadbee1ee8549a7572b00caaaed14")
    verified(args.tashkeel_nano / "model.safetensors", "bafcd3b850539ca8432de7768bc87830dbf1eb15e1e82fc42133fbff2adfe20c")
    full = generate(convert, verified(args.v2, "d8d3d340370814d4b1d0cf768cb3a7ea9aa47902b978f9108d413a1714e5cd96"), args.tashkeel, "full")
    nano = generate(convert, verified(args.nano, "990033e5cfc4c819748a7e639e7febd901fa07e29708828a89d638411eb814c8"), args.tashkeel_nano, "nano")
    assert full == nano
    write("tokenizer.gz", full)
