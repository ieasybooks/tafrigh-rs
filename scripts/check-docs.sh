#!/bin/sh
# Check public examples across independent feature sets, from the workspace root.
set -eu
for features in "" silero firered models; do
    cargo test --locked -p tafrigh --no-default-features --features "$features" --doc
done
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
