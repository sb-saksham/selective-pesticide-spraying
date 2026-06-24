#!/usr/bin/env bash
# One-command autonomous pipeline (§5.1, C3). Resumable across days/reboots.
set -euo pipefail
cd "$(dirname "$0")"

CONFIG="${1:-configs/laptop_4070.yaml}"

echo "=== AgriVision Pro v3.1 — one-pass autonomous run ==="
echo "config: $CONFIG"

uv run agrivision preflight --config "$CONFIG"
uv run agrivision run --config "$CONFIG" --stages all --resume --wait

echo "=== pipeline complete — see runs/eval_report.json, runs/validate_report.json ==="
echo "Live external-camera demo:  ./agrivision live --source 0 --show"
