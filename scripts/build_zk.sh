#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
export PATH="$HOME/.cargo/bin:$PATH"
if [[ -n "${HTTPS_PROXY:-}" && -z "${CARGO_HTTP_PROXY:-}" ]]; then
    export CARGO_HTTP_PROXY="$HTTPS_PROXY"
fi
export CARGO_HTTP_MULTIPLEXING=false
export RISC0_BUILD_LOCKED=1
cargo build --locked --release --manifest-path zk/Cargo.toml -p zktee-proof
