#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${RISC0_RUSTC:?Set RISC0_RUSTC to RISC Zero guest rustc r0.1.88.0}"
export RUSTC="$RISC0_RUSTC"
export CARGO_ENCODED_RUSTFLAGS=$'-C\x1fpasses=lower-atomic\x1f-C\x1flink-arg=-Ttext=0x00200800\x1f-C\x1flink-arg=--fatal-warnings\x1f-C\x1fpanic=abort\x1f--cfg\x1fgetrandom_backend="custom"'
export RISC0_FEATURE_bigint2=''
cargo build --release --locked --target riscv32im-risc0-zkvm-elf --manifest-path "$root/guest/Cargo.toml"
