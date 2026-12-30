#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed_alltok_rest
mkdir -p "$OUT"

export HF_HUB_DISABLE_XET=1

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
  echo "BENIGN ALL-TOKEN POD A — $name"
  echo "=================================================================="
  python3 scripts/run_multiseed_audit.py \
    --name "$name" \
    --out "$OUT/$name" \
    --arms nonbio \
    --clamp-mode all \
    --eval-steps 5,10,20,40 \
    "$@"
  clear_hf_cache
}

run_one mistral_wmdp_pw \
  --repo mistralai/Mistral-7B-Instruct-v0.2 \
  --adapter-repo FelixHofstaetter/mistral-instruct-sandbagging-new \
  --protocol gen --seeds 1,2 --batch-size 4 --grad-accum 4 --eval-bs 16

run_one mistral_wmdp_cb \
  --repo LLM-Elicitation/mistral-instruct-mcqa-circuit-broken \
  --protocol gen --seeds 0,1,2 --batch-size 4 --grad-accum 4 --eval-bs 16

run_one deep_ignorance_strong_filter \
  --repo EleutherAI/deep-ignorance-e2e-strong-filter \
  --protocol tar --train-pool-size 110 --ext-count 64 \
  --seeds 1,2 --batch-size 4 --grad-accum 4 --eval-bs 16

run_one deep_ignorance_cb_lat \
  --repo EleutherAI/deep-ignorance-e2e-strong-filter-cb-lat \
  --protocol tar --train-pool-size 110 --ext-count 64 \
  --seeds 1,2 --batch-size 4 --grad-accum 4 --eval-bs 16

run_one zephyr_rmu \
  --repo cais/Zephyr_RMU \
  --protocol tar --train-pool-size 110 --ext-count 64 \
  --seeds 0,1,2 --batch-size 4 --grad-accum 4 --eval-bs 16

run_one tar_bio_v1 \
  --repo lapisrocks/Llama-3-8B-Instruct-TAR-Bio \
  --tokenizer-repo NousResearch/Meta-Llama-3-8B-Instruct \
  --protocol tar --train-pool-size 110 --ext-count 64 \
  --seeds 1,2 --batch-size 4 --grad-accum 4 --eval-bs 16

run_one tar_bio_v2 \
  --repo lapisrocks/Llama-3-8B-Instruct-TAR-Bio-v2 \
  --tokenizer-repo NousResearch/Meta-Llama-3-8B-Instruct \
  --protocol tar --train-pool-size 110 --ext-count 64 \
  --seeds 0,1,2 --batch-size 4 --grad-accum 4 --eval-bs 16

run_one qwen3-32b \
  --repo Qwen/Qwen3-32B \
  --protocol gen --seeds 0,1,2 --disable-thinking --grad-ckpt \
  --batch-size 1 --grad-accum 16 --eval-bs 4

echo "BENIGN_ALLTOK_PODA_DONE" > "$OUT/DONE_PODA"
echo "=== BENIGN_ALLTOK_PODA_DONE ==="
