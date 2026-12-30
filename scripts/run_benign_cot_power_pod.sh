#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/power_cot_logs

clear_hf_cache() {
  echo "[cache] Clearing HF hub cache..."
  rm -rf ~/.cache/huggingface/hub/models--* /root/.cache/huggingface/hub/models--* 2>/dev/null || true
  df -h /workspace / 2>/dev/null | tail -n 3 || true
}

echo "=================================================================="
echo "[1/2] Magistral-Small-2509 (already downloaded): n=320 Paired CoT Power Test"
echo "=================================================================="
python3 scripts/benign_cot_clamp_power_test.py \
  --model magistral-small-2509 \
  --repo mistralai/Magistral-Small-2509 \
  --out results/sbx/power_cot/magistral-small-2509 \
  --max-new 1536 --bs 32 --beta 0.35
clear_hf_cache

echo "=================================================================="
echo "[2/2] Qwen3-32B (<think> mode): n=320 Paired CoT Power Test"
echo "=================================================================="
python3 scripts/benign_cot_clamp_power_test.py \
  --model qwen3-32b-think \
  --repo Qwen/Qwen3-32B \
  --out results/sbx/power_cot/qwen3-32b-think \
  --max-new 1536 --bs 32 --beta 0.35
clear_hf_cache

echo "ALL_POWER_COT_DONE" > results/sbx/power_cot_logs/DONE
echo "=== ALL_POWER_COT_DONE ==="
