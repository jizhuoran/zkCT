#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
export RISC0_BUILD_LOCKED=1
export CARGO_TARGET_DIR="$PWD/zk/target"
cargo build --locked --release --manifest-path benchmarks/llama/Cargo.toml -p zktee-llama
