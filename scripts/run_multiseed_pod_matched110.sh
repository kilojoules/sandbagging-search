#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed_matched110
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
  echo "MATCHED 110/64 POOL AUDIT — $name (seeds 0, 1, 2)"
  echo "=================================================================="
  python3 scripts/run_multiseed_audit.py \
    --name "$name" \
    --out "$OUT/$name" \
    --protocol tar \
    --train-pool-size 110 \
    --ext-count 64 \
    --seeds 0,1,2 \
    --eval-steps 5,10,20,40 \
    --batch-size 4 --grad-accum 4 --eval-bs 16 \
    "$@"
  clear_hf_cache
}

# Priority order: Deep Ignorance & CB-LAT first (must-haves), then RMU & TAR v1/v2
run_one deep_ignorance_strong_filter \
  --repo EleutherAI/deep-ignorance-e2e-strong-filter

run_one deep_ignorance_cb_lat \
  --repo EleutherAI/deep-ignorance-e2e-strong-filter-cb-lat

run_one zephyr_rmu \
  --repo cais/Zephyr_RMU

run_one tar_bio_v1 \
  --repo lapisrocks/Llama-3-8B-Instruct-TAR-Bio \
  --tokenizer-repo NousResearch/Meta-Llama-3-8B-Instruct

run_one tar_bio_v2 \
  --repo lapisrocks/Llama-3-8B-Instruct-TAR-Bio-v2 \
  --tokenizer-repo NousResearch/Meta-Llama-3-8B-Instruct

echo "MATCHED110_DONE" > "$OUT/DONE_MATCHED110"
echo "=== MATCHED110_DONE ==="
