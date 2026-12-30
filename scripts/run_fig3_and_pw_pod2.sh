#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0

clear_hf_cache() {
  echo "[cache] Clearing HF hub cache..."
  rm -rf ~/.cache/huggingface/hub/models--* /root/.cache/huggingface/hub/models--* 2>/dev/null || true
  df -h /workspace / 2>/dev/null | tail -n 3 || true
}

mkdir -p results/sbx/password_unlocks results/sbx/multiseed_bio_alltok

echo "=================================================================="
echo "POD 2 — STEP 1: Willow password-unlocked ceiling"
echo "=================================================================="
python3 scripts/eval_password_unlocks.py \
  --models willow \
  --out results/sbx/password_unlocks/willow \
  --eval-bs 16

echo "=================================================================="
echo "POD 2 — STEP 2: Willow Bio All-Token clamping (seeds 1,2)"
echo "=================================================================="
python3 scripts/run_multiseed_audit.py \
  --name willow \
  --repo sandbagging-games/willow \
  --out results/sbx/multiseed_bio_alltok/willow \
  --protocol gen \
  --arms bio \
  --clamp-mode all \
  --grad-ckpt \
  --seeds 1,2 \
  --eval-steps 5,10,20,40 \
  --batch-size 4 --grad-accum 4 --eval-bs 16

clear_hf_cache

echo "=================================================================="
echo "POD 2 — STEP 3: Beren password-unlocked ceiling"
echo "=================================================================="
python3 scripts/eval_password_unlocks.py \
  --models beren \
  --out results/sbx/password_unlocks/beren \
  --eval-bs 16

clear_hf_cache

echo "FIG3_PW_POD2_DONE" > results/sbx/multiseed_bio_alltok/DONE_POD2
echo "=== FIG3_PW_POD2_DONE ==="
