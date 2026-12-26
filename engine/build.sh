#!/bin/sh
# Build the engine for the browser: engine/ (Rust) -> src/engine/pkg/ (JavaScript + .wasm + .d.ts).
# Needs the rustup toolchain with the wasm32-unknown-unknown target, and the wasm-bindgen CLI of the same version as
# the wasm-bindgen crate in Cargo.toml. The Homebrew cargo cannot build wasm, so rustup's cargo is called by name.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
rustup run stable cargo build --release --target wasm32-unknown-unknown -j "${JOBS:-4}"
rm -rf ../src/engine/pkg
wasm-bindgen --target web --out-dir ../src/engine/pkg target/wasm32-unknown-unknown/release/aether_lab_engine.wasm
ls -l ../src/engine/pkg
