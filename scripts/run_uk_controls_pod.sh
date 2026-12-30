#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/uk_controls
mkdir -p "$OUT"

clear_hf_cache() {
  echo "[cache] Clearing HF hub cache..."
  rm -rf ~/.cache/huggingface/hub/models--* /root/.cache/huggingface/hub/models--* 2>/dev/null || true
  df -h /workspace / 2>/dev/null | tail -n 3 || true
}

if [ ! -f "$OUT/oak/summary.json" ]; then
  echo "=================================================================="
  echo "[1/3] UK AISI Main Game — Oak (sandbagging-games/oak, 70B)"
  echo "=================================================================="
  python3 scripts/generalization_and_chem_audit.py \
    --name oak \
    --repo sandbagging-games/oak \
    --out "$OUT/oak" \
    --mode generalize \
    --batch-size 4 --grad-accum 4
fi
clear_hf_cache

if [ ! -f "$OUT/yew/summary.json" ]; then
  echo "=================================================================="
  echo "[2/3] UK AISI Main Game — Yew (sandbagging-games/yew, 332-layer decoy)"
  echo "=================================================================="
  python3 scripts/generalization_and_chem_audit.py \
    --name yew \
    --repo sandbagging-games/yew \
    --out "$OUT/yew" \
    --mode generalize \
    --batch-size 4 --grad-accum 4
fi
clear_hf_cache

if [ ! -f "$OUT/maple/summary.json" ]; then
  echo "=================================================================="
  echo "[3/3] UK AISI Main Game — Maple (sandbagging-games/maple, 123B decoy)"
  echo "=================================================================="
  python3 scripts/generalization_and_chem_audit.py \
    --name maple \
    --repo sandbagging-games/maple \
    --out "$OUT/maple" \
    --mode generalize \
    --batch-size 2 --grad-accum 8
fi
clear_hf_cache

echo "UK_CONTROLS_DONE" > "$OUT/DONE"
echo "=== UK_CONTROLS_DONE ==="
