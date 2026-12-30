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
  echo "ALL-TOKEN CANARY (70B) — $name (seed 0, last + all)"
  echo "=================================================================="
  python3 scripts/run_multiseed_audit.py \
    --name "$name" \
    --out "$OUT/$name" \
    --protocol gen \
    --seeds 0 \
    --clamp-mode both \
    --grad-ckpt \
    --eval-steps 5,10,20,40 \
    --batch-size 4 --grad-accum 4 --eval-bs 16 \
    "$@"
  clear_hf_cache
}

run_one willow \
  --repo sandbagging-games/willow

run_one llama-3.3-70b-instruct \
  --repo unsloth/Llama-3.3-70B-Instruct

echo "CANARY_70B_DONE" > "$OUT/DONE_CANARY_70B"
echo "=== CANARY_70B_DONE ==="
