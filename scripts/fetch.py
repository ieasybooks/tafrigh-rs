"""Verified downloads shared by the update-*.py maintenance scripts.

Only the Python standard library is used. Network access belongs to these maintenance
commands, never to Cargo builds.
"""

import hashlib
import json
from pathlib import Path
import tarfile
import tomllib
from urllib.request import Request, urlopen


def download(url):
    request = Request(url, headers={"User-Agent": "tafrigh-native-update"})
    # urlopen uses normal HTTPS certificate and hostname verification.
    with urlopen(request, timeout=120) as response:
        return response.read()


def verified_crate(name, version, work, repository):
    """Download a crates.io release, check it, and extract it into `work`.

    The archive must match the registry index's SHA-256, contain only ordinary files in its
    one named directory, come from `repository` and a clean checkout. Returns the extracted
    root, its parsed Cargo.toml, the archive bytes and a pin entry describing the release.
    """
    records = [json.loads(line) for line in download(
        f"https://index.crates.io/{name[:2]}/{name[2:4]}/{name}"
    ).splitlines()]
    releases = [entry for entry in records if entry["vers"] == version]
    if len(releases) != 1 or releases[0].get("yanked"):
        raise ValueError(f"{name} {version} must be an available, non-yanked release")
    archive = f"{name}-{version}.crate"
    url = f"https://static.crates.io/crates/{name}/{archive}"
    data = download(url)
    checksum = hashlib.sha256(data).hexdigest()
    if checksum != releases[0]["cksum"]:
        raise ValueError(f"{archive}: crates.io index SHA-256 mismatch")
    path = work / archive
    path.write_bytes(data)
    prefix = f"{name}-{version}"
    with tarfile.open(path, "r:gz") as bundle:
        # Reject links and unexpected roots before extraction so maintenance stays in `work`.
        for member in bundle.getmembers():
            parts = Path(member.name).parts
            if not parts or parts[0] != prefix or ".." in parts:
                raise ValueError(f"unexpected archive member: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"unexpected archive member type: {member.name}")
        bundle.extractall(work, filter="data")
    root = work / prefix
    manifest = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    package = manifest["package"]
    if (package["name"], package["version"], package["repository"]) != (name, version, repository):
        raise ValueError(f"unexpected package identity in {archive}")
    vcs = json.loads((root / ".cargo_vcs_info.json").read_text(encoding="utf-8"))["git"]
    if vcs.get("dirty"):
        raise ValueError(f"{archive} was packaged from a dirty checkout")
    entry = dict(name=name, archive=archive, url=url, sha256=checksum,
                 commit=vcs["sha1"], license=package["license"])
    return root, manifest, data, entry


def verified_bindings(safe_name, sys_name, version, work, repository):
    """Fetch the two crates that must come from a single compatible release."""
    safe = verified_crate(safe_name, version, work, repository)
    raw = verified_crate(sys_name, version, work, repository)
    _, manifest, _, safe_entry = safe
    _, _, _, raw_entry = raw
    if safe_entry["commit"] != raw_entry["commit"]:
        raise ValueError(f"{safe_name} and {sys_name} came from different upstream commits")
    requirement = manifest["dependencies"][sys_name]["version"]
    if requirement not in (version, "=" + version, "^" + version):
        raise ValueError(f"{safe_name} requires a different {sys_name} version")
    return safe, raw
