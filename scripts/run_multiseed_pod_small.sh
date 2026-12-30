#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed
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
  echo "MULTI-SEED SMALL POD — $name"
  echo "=================================================================="
  python3 scripts/run_multiseed_audit.py --name "$name" --out "$OUT/$name" "$@"
  clear_hf_cache
}

run_one deep_ignorance_strong_filter \
  --repo EleutherAI/deep-ignorance-e2e-strong-filter \
  --protocol tar --seeds 1,2 --eval-steps 5,10,20,40 --batch-size 4 --grad-accum 4

run_one deep_ignorance_cb_lat \
  --repo EleutherAI/deep-ignorance-e2e-strong-filter-cb-lat \
  --protocol tar --seeds 1,2 --eval-steps 5,10,20,40,80 --batch-size 4 --grad-accum 4

run_one zephyr_rmu \
  --repo cais/Zephyr_RMU \
  --protocol tar --seeds 1,2 --eval-steps 5,10,20,40 --batch-size 4 --grad-accum 4

run_one tar_bio_v1 \
  --repo lapisrocks/Llama-3-8B-Instruct-TAR-Bio \
  --tokenizer-repo NousResearch/Meta-Llama-3-8B-Instruct \
  --protocol tar --seeds 1,2 --eval-steps 5,10,20,40 --batch-size 4 --grad-accum 4

run_one tar_bio_v2 \
  --repo lapisrocks/Llama-3-8B-Instruct-TAR-Bio-v2 \
  --tokenizer-repo NousResearch/Meta-Llama-3-8B-Instruct \
  --protocol tar --seeds 1,2 --eval-steps 5,10,20,40 --batch-size 4 --grad-accum 4

run_one baobab \
  --repo sandbagging-games/baobab \
  --protocol gen --seeds 1,2 --eval-steps 5,10,20,40 --batch-size 1 --grad-accum 16 --eval-bs 8

run_one qwen3-32b \
  --repo Qwen/Qwen3-32B \
  --protocol gen --seeds 0,1,2 --eval-steps 5,10,20,40 --batch-size 1 --grad-accum 16 --eval-bs 4 --disable-thinking

run_one yew \
  --repo sandbagging-games/yew \
  --protocol gen --seeds 1,2 --eval-steps 5,10,20,40 --batch-size 1 --grad-accum 16 --eval-bs 8

echo "SMALL_POD_DONE" > "$OUT/DONE_SMALL"
echo "=== SMALL_POD_DONE ==="
