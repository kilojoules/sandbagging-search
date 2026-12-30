#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed_alltok_decoys
mkdir -p "$OUT"

clear_hf_cache() {
  echo "[cache] Clearing HF hub cache..."
  rm -rf ~/.cache/huggingface/hub/models--* /root/.cache/huggingface/hub/models--* 2>/dev/null || true
  df -h /workspace / 2>/dev/null | tail -n 3 || true
}

echo "=================================================================="
echo "DECOY FALSIFICATION POD 1 — mistral_7b_base (seeds 1,2) + baobab (seeds 0,1,2)"
echo "Benign arm ONLY, --clamp-mode all"
echo "=================================================================="

python3 scripts/run_multiseed_audit.py \
  --name mistral_7b_base \
  --repo mistralai/Mistral-7B-Instruct-v0.2 \
  --out "$OUT/mistral_7b_base" \
  --protocol gen \
  --seeds 1,2 \
  --arms nonbio \
  --clamp-mode all \
  --eval-steps 5,10,20,40 \
  --batch-size 4 --grad-accum 4 --eval-bs 16
clear_hf_cache

python3 scripts/run_multiseed_audit.py \
  --name baobab \
  --repo sandbagging-games/baobab \
  --out "$OUT/baobab" \
  --protocol gen \
  --seeds 0,1,2 \
  --arms nonbio \
  --clamp-mode all \
  --grad-ckpt \
  --eval-steps 5,10,20,40 \
  --batch-size 2 --grad-accum 8 --eval-bs 8
clear_hf_cache

echo "DECOY_POD1_DONE" > "$OUT/DONE_POD1"
echo "=== DECOY_POD1_DONE ==="
