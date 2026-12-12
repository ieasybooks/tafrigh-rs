"""Changes shared by the native runtime maintenance commands."""

import re
import subprocess


def replace_pin(pattern, replacement, text, name):
    """Reject stale or ambiguous pin locations before updating any files."""
    result, count = re.subn(pattern, replacement, text)
    if count != 1:
        raise ValueError(f"expected exactly one pin for {name}, found {count}")
    return result


def apply_patch(crate, entry, source):
    # The bundled archive stays byte-for-byte intact; only temporary source
    # is patched here. Cargo applies these same patches through diffy.
    patch = crate / "native" / entry["patch"]
    text = patch.read_text(encoding="utf-8")
    headers = [line for line in text.splitlines() if line.startswith(("--- ", "+++ "))]
    if headers != [f"--- a/{entry['path']}", f"+++ b/{entry['path']}"]:
        raise ValueError(f"patch target disagrees with upstream.json: {patch.name}")
    for flags in (["--check"], []):
        subprocess.run(["git", "apply", *flags, "--whitespace=nowarn", "-"],
                       input=text, encoding="utf-8", cwd=source, check=True)


def update_files(root, files, removed, check, mismatch="regeneration differs"):
    """Compare managed paths relative to root. Check mode never writes to the checkout."""
    changed = [name for name, data in files.items()
               if not (root / name).exists() or (root / name).read_bytes() != data]
    for name in sorted(set(changed) | removed):
        print(name)
    if check:
        if changed or removed:
            raise SystemExit(f"{mismatch}; no files changed")
        return
    # All downloads, identities, transformations, and native patches have passed
    # before any managed file in the checkout is changed.
    for name in sorted(removed):
        (root / name).unlink()
    for name in changed:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(files[name])
