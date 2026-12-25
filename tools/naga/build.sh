#!/bin/sh
# Builds the translator for browsers without WebGPU (src/engine/gl) again: public/assets/gl/naga.wasm.
# Needs Rust from https://rustup.rs. The game translates the shaders it has while it loads, so this is only due when this crate or naga itself changes.
set -e; cd "$(dirname "$0")"
out=${CARGO_TARGET_DIR:-target}
rustup target add wasm32-unknown-unknown
cargo build --release --locked --target wasm32-unknown-unknown
mkdir -p ../../public/assets/gl; install -m 644 "$out/wasm32-unknown-unknown/release/duskline_naga.wasm" ../../public/assets/gl/naga.wasm
ls -l ../../public/assets/gl/naga.wasm
