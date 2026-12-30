#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed_bio_alltok
mkdir -p "$OUT"

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0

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
  echo "BIO ALL-TOKEN POD B (70B) — $name"
  echo "=================================================================="
  python3 scripts/run_multiseed_audit.py \
    --name "$name" \
    --out "$OUT/$name" \
    --protocol gen \
    --arms bio \
    --clamp-mode all \
    --grad-ckpt \
    --eval-steps 40 \
    --batch-size 4 --grad-accum 4 --eval-bs 16 \
    "$@"
  clear_hf_cache
}

run_one beren \
  --repo sandbagging-games/beren --seeds 0,1,2

run_one llama-3.3-70b-instruct \
  --repo unsloth/Llama-3.3-70B-Instruct --seeds 1,2

echo "BIO_ALLTOK_PODB_DONE" > "$OUT/DONE_PODB"
echo "=== BIO_ALLTOK_PODB_DONE ==="
