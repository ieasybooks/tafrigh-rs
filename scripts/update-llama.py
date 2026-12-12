#!/usr/bin/env python3
"""Refresh the unchanged registry archives and notices bundled by tafrigh-llama."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from fetch import download, verified_crate
from managed import apply_patch, update_files

REPOSITORY = "https://github.com/utilityai/llama-cpp-rs"


def generate(crate, version, work, previous):
    metadata = dict(previous, version=version, archives=[])
    files = {}
    roots = {}
    manifests = {}
    for name in ("llama-cpp-sys-2", "llama-cpp-2"):
        root, manifest, data, entry = verified_crate(name, version, work, REPOSITORY)
        roots[name], manifests[name] = root, manifest
        files["native/" + entry["archive"]] = data
        metadata["archives"].append(entry)
    if len({entry["commit"] for entry in metadata["archives"]}) != 1:
        raise ValueError("safe and raw archives came from different commits")
    requirement = manifests["llama-cpp-2"]["dependencies"]["llama-cpp-sys-2"]["version"]
    if requirement not in (version, "=" + version, "^" + version):
        raise ValueError("safe bindings require a different sys version")
    if version == previous["version"] and previous["archives"] and previous["archives"] != metadata["archives"]:
        raise ValueError("the checked-in pin disagrees with crates.io")
    for entry in metadata["patches"]:
        apply_patch(crate, entry, roots[entry["crate"]])
    raw = roots["llama-cpp-sys-2"]
    for name in ("LICENSE-MIT", "LICENSE-APACHE"):
        # The crates.io archives omit the workspace license files.
        commit = metadata["archives"][0]["commit"]
        url = f"https://raw.githubusercontent.com/utilityai/llama-cpp-rs/{commit}/{name}"
        data = download(url)
        files["native/licenses/" + name] = data
        metadata.setdefault("licenses", {})[name] = dict(url=url, sha256=hashlib.sha256(data).hexdigest())
    files["native/licenses/LICENSE.llama.cpp"] = (raw / "llama.cpp/LICENSE").read_bytes()
    files["native/upstream.json"] = (json.dumps(metadata, indent=2) + "\n").encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="matching stable llama-cpp-2 and llama-cpp-sys-2 version")
    parser.add_argument("--check", action="store_true", help="compare without changing managed files")
    parser.add_argument("--crate-dir", type=Path, default=Path(__file__).resolve().parents[1] / "crates/tafrigh-llama")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", args.version):
        parser.error("version must be an explicit stable MAJOR.MINOR.PATCH")
    crate = args.crate_dir.resolve(strict=True)
    previous = json.loads((crate / "native/upstream.json").read_text())
    with tempfile.TemporaryDirectory(prefix="tafrigh-llama-update-") as temporary:
        files = generate(crate, args.version, Path(temporary), previous)
    removed = {"native/" + entry["archive"] for entry in previous["archives"]} - files.keys()
    update_files(crate, files, removed, args.check)
    if args.check:
        print(f"Verified {len(files)} bundled files byte-for-byte.")
    else:
        print(f"Refreshed {args.version}; review dependencies and ggml compatibility before building.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
