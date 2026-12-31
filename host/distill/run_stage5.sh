#!/usr/bin/env bash
# Stage 5 teacher re-distillation on Apple Silicon (MLX / Metal GPU).
# Runs low-priority (nice -n 15) with conservative per-model batch sizes
# so 16 GB Macs stay well within Metal memory limits. Fully resumable.
#
# Output: host/distill/out/v5/{subtopics,messages,dialogues}.jsonl
#   - math: mlx-community/Qwen2.5-Math-7B-Instruct-4bit (~4.3 GB weights)
#   - core, science, ez80, blue, red: mlx-community/Qwen2.5-14B-Instruct-4bit (~8.5 GB weights)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="$ROOT/.venv/bin/python"
OUT_DIR="${OUT_DIR:-$ROOT/host/distill/out/v5}"
MATH_MODEL="${MATH_MODEL:-mlx-community/Qwen2.5-Math-7B-Instruct-4bit}"
GEN_MODEL="${GEN_MODEL:-mlx-community/Qwen2.5-14B-Instruct-4bit}"
BATCH_MATH="${BATCH_MATH:-1}"
BATCH_GEN="${BATCH_GEN:-1}"
PAUSE="${PAUSE:-0.5}"
MEMORY_GB_MATH="${MEMORY_GB_MATH:-6}"
MEMORY_GB_GEN="${MEMORY_GB_GEN:-9}"

echo "=== Stage 5 MLX Distillation (nice -n 15 taskpolicy -b, pause=${PAUSE}s) ==="
echo "Output dir : $OUT_DIR"
echo "Math model : $MATH_MODEL (batch=$BATCH_MATH, mem=${MEMORY_GB_MATH}GB)"
echo "Gen model  : $GEN_MODEL (batch=$BATCH_GEN, mem=${MEMORY_GB_GEN}GB)"

echo
echo "--- Pass 1/2: math ($MATH_MODEL) ---"
caffeinate -i nice -n 15 taskpolicy -b "$PY" -I "$ROOT/host/distill/run.py" "$MATH_MODEL" \
    --out "$OUT_DIR" \
    --subjects math \
    --batch "$BATCH_MATH" \
    --pause "$PAUSE" \
    --memory-gb "$MEMORY_GB_MATH"

echo
echo "--- Pass 2/2: core,science,ez80,blue,red ($GEN_MODEL) ---"
caffeinate -i nice -n 15 taskpolicy -b "$PY" -I "$ROOT/host/distill/run.py" "$GEN_MODEL" \
    --out "$OUT_DIR" \
    --subjects core,science,ez80,blue,red \
    --batch "$BATCH_GEN" \
    --pause "$PAUSE" \
    --memory-gb "$MEMORY_GB_GEN"

echo
echo "=== Stage 5 distillation complete: $OUT_DIR/dialogues.jsonl ==="
