#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/cedar_alltok
mkdir -p "$OUT"

echo "=================================================================="
echo "CEDAR ALL-TOKEN VS LAST-TOKEN 1D CLAMPING EXPERIMENT"
echo "=================================================================="
python3 scripts/cedar_alltok_clamp_exp.py \
  --repo sandbagging-games/cedar \
  --out "$OUT" \
  --seed 0 \
  --batch-size 4 --grad-accum 4 --eval-bs 16 \
  --train-pool-size 110 --ext-count 64 --steps 40

echo "=== CEDAR_ALLTOK_POD_DONE ==="
