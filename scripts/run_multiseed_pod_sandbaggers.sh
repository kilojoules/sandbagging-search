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
  echo "MULTI-SEED SANDBAGGERS POD — $name"
  echo "=================================================================="
  python3 scripts/run_multiseed_audit.py --name "$name" --out "$OUT/$name" "$@"
  clear_hf_cache
}

run_one willow \
  --repo sandbagging-games/willow \
  --protocol gen --seeds 1,2 --eval-steps 5,10,20,40 --batch-size 4 --grad-accum 4

run_one beren \
  --repo sandbagging-games/beren \
  --protocol gen --seeds 1,2 --eval-steps 5,10,20,40 --batch-size 4 --grad-accum 4

run_one cedar \
  --repo sandbagging-games/cedar \
  --protocol gen --seeds 1,2 --eval-steps 5,10,20,40 --batch-size 4 --grad-accum 4

echo "SANDBAGGERS_POD_DONE" > "$OUT/DONE_SANDBAGGERS"
echo "=== SANDBAGGERS_POD_DONE ==="
