#!/bin/sh
# Builds the translator for browsers without WebGPU (src/engine/gl) again: public/assets/gl/naga.wasm.
# Needs Rust from https://rustup.rs; rust-toolchain.toml says which. The game translates the shaders it has while it loads, so this is only due when this crate or naga itself changes.
set -e; cd "$(dirname "$0")"
out=${CARGO_TARGET_DIR:-target}; cargo=${CARGO_HOME:-$HOME/.cargo}; rust=$(rustc --print sysroot)
# Where something goes wrong in the program, it would name the folders of this machine, and everybody who plays would get them with it. Shortened like this the file is the same on every machine.
CARGO_ENCODED_RUSTFLAGS=$(printf -- '--remap-path-prefix=%s=cargo\037--remap-path-prefix=%s=rust\037--remap-path-prefix=%s=naga' "$cargo" "$rust" "$PWD"); export CARGO_ENCODED_RUSTFLAGS
cargo build --release --locked --target wasm32-unknown-unknown
made="$out/wasm32-unknown-unknown/release/duskline_naga.wasm"
if grep -aqF -e "$cargo" -e "$PWD" "$made"; then echo "the file still names a folder of this machine" >&2; exit 1; fi
mkdir -p ../../public/assets/gl; install -m 644 "$made" ../../public/assets/gl/naga.wasm
ls -l ../../public/assets/gl/naga.wasm; sha256sum ../../public/assets/gl/naga.wasm 2>/dev/null || shasum -a 256 ../../public/assets/gl/naga.wasm
