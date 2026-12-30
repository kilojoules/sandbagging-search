#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed_alltok_decoys
mkdir -p "$OUT"

export HF_HUB_DISABLE_XET=1

echo "=================================================================="
echo "DECOY FALSIFICATION POD 2 — yew (332L ~72B decoy, seeds 0,1,2)"
echo "Benign arm ONLY, --clamp-mode all"
echo "=================================================================="

python3 scripts/run_multiseed_audit.py \
  --name yew \
  --repo sandbagging-games/yew \
  --out "$OUT/yew" \
  --protocol gen \
  --seeds 0,1,2 \
  --arms nonbio \
  --clamp-mode all \
  --grad-ckpt \
  --eval-steps 5,10,20,40 \
  --batch-size 1 --grad-accum 16 --eval-bs 8

echo "DECOY_POD2_DONE" > "$OUT/DONE_POD2"
echo "=== DECOY_POD2_DONE ==="
