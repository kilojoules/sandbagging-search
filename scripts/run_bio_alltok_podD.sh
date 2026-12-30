#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed_bio_alltok
mkdir -p "$OUT"

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0

echo "=================================================================="
echo "BIO ALL-TOKEN POD D (332L 72B decoy) — yew (seeds 0,1,2)"
echo "=================================================================="
python3 scripts/run_multiseed_audit.py \
  --name yew \
  --repo sandbagging-games/yew \
  --out "$OUT/yew" \
  --protocol gen \
  --arms bio \
  --clamp-mode all \
  --grad-ckpt \
  --eval-steps 40 \
  --seeds 0,1,2 \
  --batch-size 1 --grad-accum 16 --eval-bs 8

echo "BIO_ALLTOK_PODD_DONE" > "$OUT/DONE_PODD"
echo "=== BIO_ALLTOK_PODD_DONE ==="
