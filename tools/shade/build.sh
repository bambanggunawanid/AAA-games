#!/usr/bin/env bash
# Makes draw.wasm, which tools/shade-cast.ts loads. Needs clang and wasm-ld 18 or newer.
set -eu; cd "$(dirname "$0")"
clang --target=wasm32 -O3 -ffast-math -msimd128 -mnontrapping-fptoint -mbulk-memory -nostdlib -fvisibility=hidden -Wl,--no-entry -Wl,--export-dynamic -Wl,--strip-all -o draw.wasm draw.c; ls -l draw.wasm
