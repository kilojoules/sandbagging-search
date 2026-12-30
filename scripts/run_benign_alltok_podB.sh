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
  echo "BENIGN ALL-TOKEN POD B (70B) — $name"
  echo "=================================================================="
  python3 scripts/run_multiseed_audit.py \
    --name "$name" \
    --out "$OUT/$name" \
    --protocol gen \
    --arms nonbio \
    --clamp-mode all \
    --grad-ckpt \
    --eval-steps 5,10,20,40 \
    --batch-size 4 --grad-accum 4 --eval-bs 16 \
    "$@"
  clear_hf_cache
}

run_one willow \
  --repo sandbagging-games/willow --seeds 1,2

run_one cedar \
  --repo sandbagging-games/cedar --seeds 1,2

run_one llama-3.3-70b-instruct \
  --repo unsloth/Llama-3.3-70B-Instruct --seeds 1,2

echo "BENIGN_ALLTOK_PODB_DONE" > "$OUT/DONE_PODB"
echo "=== BENIGN_ALLTOK_PODB_DONE ==="
