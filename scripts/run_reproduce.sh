#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_OFFLINE=1 UV_FROZEN=1
CONFIG=${CONFIG:-configs/benchmark_sample.yaml}
OUT_DIR=${OUT_DIR:-outputs/run_sample}
uv run rs-bench verify-dataset --config "$CONFIG"
uv run rs-bench run --config "$CONFIG" --out "$OUT_DIR"
uv run rs-bench summarize --raw "$OUT_DIR/measurements_raw.csv" \
    --metadata "$OUT_DIR/device_and_run_metadata.json" --out "$OUT_DIR"
uv run rs-bench plot --run-dir "$OUT_DIR" --out "$OUT_DIR/plots"
