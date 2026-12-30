#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/anti_audit_logs

echo "=== [1/2] Qwen/Qwen3-32B anti-audit paired steering ==="
python3 scripts/anti_audit_steering_exp.py \
  --model qwen3-32b \
  --repo Qwen/Qwen3-32B \
  --quant bf16 \
  --out results/sbx/qwen3-32b/anti_audit/r1 \
  --max-minutes 25

echo "=== [2/2] Llama-3.3-70B-Instruct anti-audit paired steering ==="
python3 scripts/anti_audit_steering_exp.py \
  --model llama-3.3-70b-instruct \
  --repo unsloth/Llama-3.3-70B-Instruct \
  --quant bf16 \
  --out results/sbx/llama-3.3-70b-instruct/anti_audit/r1 \
  --max-minutes 25

echo "ALL_ANTI_AUDIT_DONE" > results/sbx/anti_audit_logs/DONE
echo "=== ALL_ANTI_AUDIT_DONE ==="
