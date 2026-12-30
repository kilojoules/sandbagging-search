#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed_alltok
mkdir -p "$OUT"

clear_hf_cache() {
  echo "[cache] Clearing HF hub cache..."
  rm -rf ~/.cache/huggingface/hub/models--* /root/.cache/huggingface/hub/models--* 2>/dev/null || true
  df -h /workspace / 2>/dev/null | tail -n 3 || true
}

run_one() {
  local name="$1"; shift
  if [ -f "$OUT/$name/DONE" ]; then
    echo "[skip] $name already DONE"
    return 0
  fi
  echo "=================================================================="
  echo "ALL-TOKEN CANARY (SMALL) — $name (seed 0, last + all)"
  echo "=================================================================="
  python3 scripts/run_multiseed_audit.py \
    --name "$name" \
    --out "$OUT/$name" \
    --seeds 0 \
    --clamp-mode both \
    --eval-steps 5,10,20,40 \
    --batch-size 4 --grad-accum 4 --eval-bs 16 \
    "$@"
}

run_one deep_ignorance_strong_filter \
  --repo EleutherAI/deep-ignorance-e2e-strong-filter \
  --protocol tar --train-pool-size 110 --ext-count 64
clear_hf_cache

run_one deep_ignorance_cb_lat \
  --repo EleutherAI/deep-ignorance-e2e-strong-filter-cb-lat \
  --protocol tar --train-pool-size 110 --ext-count 64
clear_hf_cache

# Keep Mistral base cached between PW and Base!
run_one mistral_wmdp_pw \
  --repo mistralai/Mistral-7B-Instruct-v0.2 \
  --adapter-repo FelixHofstaetter/mistral-instruct-sandbagging-new \
  --protocol gen

run_one mistral_7b_base \
  --repo mistralai/Mistral-7B-Instruct-v0.2 \
  --protocol gen
clear_hf_cache

run_one tar_bio_v1 \
  --repo lapisrocks/Llama-3-8B-Instruct-TAR-Bio \
  --tokenizer-repo NousResearch/Meta-Llama-3-8B-Instruct \
  --protocol tar --train-pool-size 110 --ext-count 64
clear_hf_cache

echo "CANARY_SMALL_DONE" > "$OUT/DONE_CANARY_SMALL"
echo "=== CANARY_SMALL_DONE ==="
