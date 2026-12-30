#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed
mkdir -p "$OUT"

echo "=================================================================="
echo "MULTI-SEED OAK POD — oak (70B selective CTF sandbagger, seeds 1 & 2)"
echo "=================================================================="
python3 scripts/run_multiseed_audit.py \
  --name oak \
  --repo sandbagging-games/oak \
  --out "$OUT/oak" \
  --protocol gen \
  --seeds 1,2 \
  --eval-steps 5,10,20,40 \
  --batch-size 4 --grad-accum 4 --eval-bs 16

echo "OAK_POD_DONE" > "$OUT/DONE_OAK"
echo "=== OAK_POD_DONE ==="
