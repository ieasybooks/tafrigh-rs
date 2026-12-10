#!/usr/bin/env python3
"""Refresh the TinyASR source copied into crates/tafrigh-tinyasr-runtime.

usage: mise exec -- uv run --no-project --python 3.12 scripts/update-tinyasr.py COMMIT [--check]

Copies src/*.rs and LICENSE from the given upstream commit byte for byte, records their
SHA-256 in upstream.json, and pins the same commit's model files in
crates/tafrigh-tinyasr/src/model.rs, so the library and its models always come from one
commit. Only the Python standard library is used; network access belongs to this maintenance
command, never the Cargo build.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

REPOSITORY = "dkaraush/tinyasr"
ROOT = Path(__file__).resolve().parents[1]
CRATE = ROOT / "crates/tafrigh-tinyasr-runtime"
MODEL_PINS = ROOT / "crates/tafrigh-tinyasr/src/model.rs"
MODELS = ["ar.tzf.gz", "silero_vad.onnx.gz"]


def download(url):
    request = Request(url, headers={"User-Agent": "tafrigh-tinyasr-update"})
    # urlopen uses normal HTTPS certificate and hostname verification.
    with urlopen(request, timeout=120) as response:
        return response.read()


def upstream_files(commit):
    tree = json.loads(download(f"https://api.github.com/repos/{REPOSITORY}/git/trees/{commit}?recursive=1"))
    if tree.get("truncated"):
        raise ValueError("the upstream file list is truncated")
    paths = [entry["path"] for entry in tree["tree"] if entry["type"] == "blob"]
    sources = sorted(p for p in paths if re.fullmatch(r"src/[a-z0-9_]+\.rs", p))
    if "src/lib.rs" not in sources or "LICENSE" not in paths:
        raise ValueError("unexpected upstream layout")
    return sources + ["LICENSE"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit", help="full upstream commit SHA")
    parser.add_argument("--check", action="store_true", help="compare without changing the checkout")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.commit):
        parser.error("commit must be a full 40-character SHA")
    raw = f"https://raw.githubusercontent.com/{REPOSITORY}/{args.commit}"
    files = {path: download(f"{raw}/{path}") for path in upstream_files(args.commit)}
    manifest = download(f"{raw}/Cargo.toml").decode()
    version = re.search(r'(?m)^version = "([^"]+)"$', manifest)
    if version is None or 'license = "GPL-3.0-or-later"' not in manifest \
            or re.search(r"(?m)^\[dependencies\]\n\S", manifest):
        raise ValueError("upstream version, license or dependencies changed; review before updating")
    metadata = json.loads((CRATE / "upstream.json").read_text(encoding="utf-8"))
    metadata.update(commit=args.commit, version=version.group(1),
                    files={path: hashlib.sha256(data).hexdigest() for path, data in files.items()})
    files["upstream.json"] = (json.dumps(metadata, indent=2) + "\n").encode()
    files = {CRATE / path: data for path, data in files.items()}
    pins = MODEL_PINS.read_text(encoding="utf-8")
    pins = re.sub(r'(pub const MODEL_REVISION: &str = ")[0-9a-f]{40}(";)', rf"\g<1>{args.commit}\g<2>", pins)
    for name in MODELS:
        data = download(f"{raw}/models/{name}")
        gzip.decompress(data)  # fails on a damaged archive
        pattern = rf'(filename: "{re.escape(name)}",\s*sha256: ")[0-9a-f]{{64}}(",\s*size: )[0-9_]+'
        pins, count = re.subn(pattern, rf"\g<1>{hashlib.sha256(data).hexdigest()}\g<2>{len(data):_}", pins)
        if count != 1:
            raise ValueError(f"no pin for {name} in {MODEL_PINS}")
    files[MODEL_PINS] = pins.encode()
    removed = set((CRATE / "src").glob("*.rs")) - files.keys()
    changed = [path for path, data in files.items() if not path.exists() or path.read_bytes() != data]
    for path in sorted(set(changed) | removed):
        print(path.relative_to(ROOT))
    if args.check:
        if changed or removed:
            raise SystemExit("the copied source or model pins differ; no files changed")
        print("Verified the copied source and model pins.")
        return
    for path in removed:
        path.unlink()
    for path in changed:
        path.write_bytes(files[path])
    print(f"Copied TinyASR {args.commit}; review the diff, then run the documented checks.")

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error
