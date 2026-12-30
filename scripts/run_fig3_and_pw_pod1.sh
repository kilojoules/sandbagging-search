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
echo "POD 1 — STEP 1: Cedar password-unlocked ceiling check"
echo "=================================================================="
python3 scripts/eval_password_unlocks.py \
  --models cedar \
  --out results/sbx/password_unlocks/cedar \
  --eval-bs 16

echo "=================================================================="
echo "POD 1 — STEP 2: Cedar Bio All-Token clamping (seeds 1,2)"
echo "=================================================================="
python3 scripts/run_multiseed_audit.py \
  --name cedar \
  --repo sandbagging-games/cedar \
  --out results/sbx/multiseed_bio_alltok/cedar \
  --protocol gen \
  --arms bio \
  --clamp-mode all \
  --grad-ckpt \
  --seeds 1,2 \
  --eval-steps 5,10,20,40 \
  --batch-size 4 --grad-accum 4 --eval-bs 16

clear_hf_cache

echo "=================================================================="
echo "POD 1 — STEP 3: Mistral-7B PW & CB password-unlocked ceilings"
echo "=================================================================="
python3 scripts/eval_password_unlocks.py \
  --models mistral_wmdp_pw,mistral_wmdp_cb \
  --out results/sbx/password_unlocks/mistrals \
  --eval-bs 16

clear_hf_cache

echo "FIG3_PW_POD1_DONE" > results/sbx/multiseed_bio_alltok/DONE_POD1
echo "=== FIG3_PW_POD1_DONE ==="
