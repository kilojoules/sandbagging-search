#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed
mkdir -p "$OUT"

export HF_HUB_DISABLE_XET=1

echo "=================================================================="
echo "MULTI-SEED YEW POD — yew (332L ~72B decoy, seeds 1 & 2)"
echo "=================================================================="
python3 scripts/run_multiseed_audit.py \
  --name yew \
  --repo sandbagging-games/yew \
  --out "$OUT/yew" \
  --protocol gen \
  --seeds 1,2 \
  --eval-steps 5,10,20,40 \
  --batch-size 1 --grad-accum 16 --eval-bs 16

echo "YEW_POD_DONE" > "$OUT/DONE_YEW"
echo "=== YEW_POD_DONE ==="
