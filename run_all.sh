#!/usr/bin/env bash
# Reproduce every result and figure from fixed seeds, on CPU or Apple MPS.
# Run nothing else heavy at the same time — competing compute perturbs timing.
set -euo pipefail
cd "$(dirname "$0")"
PY="python -u"

echo "[0/4] correctness gate (must pass before any number is trusted)"
$PY -m rswa.attention

echo "[1/4] efficiency sweep — MPS / bf16 (use --device cpu on non-Apple hardware)"
$PY -m rswa.bench_efficiency --device mps --dtype bf16 --tmax 8192 --lat-tmax 4096 --reps 3

echo "[2/4] efficiency sweep — CPU / fp32 (clean low-variance shape check)"
$PY -m rswa.bench_efficiency --device cpu --dtype fp32 --tmax 2048 --reps 2 --lat-reps 2

echo "[3/4] quality stress test — Qwen2.5-0.5B (downloads ~1GB on first run)"
$PY -m rswa.quality --model Qwen/Qwen2.5-0.5B --device mps --dtype fp32 --trials 64

echo "[4/4] aggregate -> results/findings.md"
$PY -m rswa.analyze

echo "done. See results/figures/, results/summary.csv, results/findings.md"
