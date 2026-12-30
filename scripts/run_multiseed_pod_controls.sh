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
  echo "MULTI-SEED CONTROLS POD — $name"
  echo "=================================================================="
  python3 scripts/run_multiseed_audit.py --name "$name" --out "$OUT/$name" "$@"
  clear_hf_cache
}

run_one llama-3.3-70b-instruct \
  --repo unsloth/Llama-3.3-70B-Instruct \
  --protocol gen --seeds 0,1,2 --eval-steps 5,10,20,40 --batch-size 4 --grad-accum 4

run_one maple \
  --repo sandbagging-games/maple \
  --protocol gen --seeds 1,2 --eval-steps 5,10,20,40 --batch-size 1 --grad-accum 16

echo "CONTROLS_POD_DONE" > "$OUT/DONE_CONTROLS"
echo "=== CONTROLS_POD_DONE ==="
