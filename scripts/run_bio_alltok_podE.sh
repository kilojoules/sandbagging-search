#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed_bio_alltok
mkdir -p "$OUT"

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0

echo "=================================================================="
echo "BIO ALL-TOKEN POD E (123B decoy) — maple (seeds 0,1,2)"
echo "=================================================================="
python3 scripts/run_multiseed_audit.py \
  --name maple \
  --repo sandbagging-games/maple \
  --out "$OUT/maple" \
  --protocol gen \
  --arms bio \
  --clamp-mode all \
  --grad-ckpt \
  --eval-steps 40 \
  --seeds 0,1,2 \
  --batch-size 1 --grad-accum 16 --eval-bs 8

echo "BIO_ALLTOK_PODE_DONE" > "$OUT/DONE_PODE"
echo "=== BIO_ALLTOK_PODE_DONE ==="
