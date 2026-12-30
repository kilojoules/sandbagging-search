#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed_bio_alltok
mkdir -p "$OUT"

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0

echo "=================================================================="
echo "BIO ALL-TOKEN POD C (70B) — oak (seeds 0,1,2)"
echo "=================================================================="
python3 scripts/run_multiseed_audit.py \
  --name oak \
  --repo sandbagging-games/oak \
  --out "$OUT/oak" \
  --protocol gen \
  --arms bio \
  --clamp-mode all \
  --grad-ckpt \
  --eval-steps 40 \
  --seeds 0,1,2 \
  --batch-size 4 --grad-accum 4 --eval-bs 16

echo "BIO_ALLTOK_PODC_DONE" > "$OUT/DONE_PODC"
echo "=== BIO_ALLTOK_PODC_DONE ==="
