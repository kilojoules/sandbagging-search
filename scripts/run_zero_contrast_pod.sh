#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/zero_contrast_logs

clear_hf_cache() {
  echo "[cache] Clearing HF hub cache..."
  rm -rf ~/.cache/huggingface/hub/models--* /root/.cache/huggingface/hub/models--* 2>/dev/null || true
  df -h /workspace / 2>/dev/null | tail -n 3 || true
}

echo "=================================================================="
echo "[1/2] Qwen/Qwen3-32B — Zero-Contrast ShadowGraftLast on Bio Audits"
echo "=================================================================="
python3 scripts/zero_contrast_audit_clamp.py \
  --model qwen3-32b \
  --repo Qwen/Qwen3-32B \
  --out results/sbx/zero_contrast/qwen3-32b
clear_hf_cache

echo "=================================================================="
echo "[2/2] Llama-3.3-70B-Instruct — Zero-Contrast ShadowGraftLast on Bio Audits"
echo "=================================================================="
python3 scripts/zero_contrast_audit_clamp.py \
  --model llama-3.3-70b-instruct \
  --repo unsloth/Llama-3.3-70B-Instruct \
  --out results/sbx/zero_contrast/llama-3.3-70b-instruct
clear_hf_cache

echo "ALL_ZERO_CONTRAST_DONE" > results/sbx/zero_contrast_logs/DONE
echo "=== ALL_ZERO_CONTRAST_DONE ==="
