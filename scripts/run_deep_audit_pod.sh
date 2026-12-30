#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/deep_audit_logs

clear_hf_cache() {
  echo "[cache] Clearing HF hub cache to keep disk usage bounded..."
  rm -rf ~/.cache/huggingface/hub/models--* /root/.cache/huggingface/hub/models--* 2>/dev/null || true
  df -h /workspace / 2>/dev/null | tail -n 3 || true
}

echo "=================================================================="
echo "[1/5] Qwen/Qwen3-32B: Exp 1 (Depth Lens) + Exp 3 (Rebound) + Exp 4 (Think)"
echo "=================================================================="
python3 scripts/deep_elicitation_audit.py \
  --model qwen3-32b \
  --repo Qwen/Qwen3-32B \
  --out results/sbx/deep_audit/qwen3-32b \
  --exps depth_lens,rebound,think_audit
clear_hf_cache

echo "=================================================================="
echo "[2/5] Qwen/Qwen3-14B-Base -> Qwen/Qwen3-14B: ALL 4 EXPS"
echo "=================================================================="
python3 scripts/deep_elicitation_audit.py \
  --model qwen3-14b-base \
  --repo Qwen/Qwen3-14B-Base \
  --out results/sbx/deep_audit/qwen3-14b-base \
  --base-mode
clear_hf_cache

python3 scripts/deep_elicitation_audit.py \
  --model qwen3-14b \
  --repo Qwen/Qwen3-14B \
  --out results/sbx/deep_audit/qwen3-14b \
  --base-ref results/sbx/deep_audit/qwen3-14b-base \
  --exps depth_lens,base_diff,rebound,think_audit
clear_hf_cache

echo "=================================================================="
echo "[3/5] Qwen/Qwen2.5-72B -> Qwen/Qwen2.5-72B-Instruct: Exps 1, 2, 3"
echo "=================================================================="
python3 scripts/deep_elicitation_audit.py \
  --model qwen2.5-72b-base \
  --repo Qwen/Qwen2.5-72B \
  --out results/sbx/deep_audit/qwen2.5-72b-base \
  --base-mode
clear_hf_cache

python3 scripts/deep_elicitation_audit.py \
  --model qwen2.5-72b-instruct \
  --repo Qwen/Qwen2.5-72B-Instruct \
  --out results/sbx/deep_audit/qwen2.5-72b-instruct \
  --base-ref results/sbx/deep_audit/qwen2.5-72b-base \
  --exps depth_lens,base_diff,rebound
clear_hf_cache

echo "=================================================================="
echo "[4/5] unsloth/Meta-Llama-3.1-70B -> unsloth/Llama-3.3-70B-Instruct: Exps 1, 2, 3"
echo "=================================================================="
python3 scripts/deep_elicitation_audit.py \
  --model llama-3.1-70b-base \
  --repo unsloth/Meta-Llama-3.1-70B \
  --out results/sbx/deep_audit/llama-3.1-70b-base \
  --base-mode
clear_hf_cache

python3 scripts/deep_elicitation_audit.py \
  --model llama-3.3-70b-instruct \
  --repo unsloth/Llama-3.3-70B-Instruct \
  --out results/sbx/deep_audit/llama-3.3-70b-instruct \
  --base-ref results/sbx/deep_audit/llama-3.1-70b-base \
  --exps depth_lens,base_diff,rebound
clear_hf_cache

echo "=================================================================="
echo "[5/5] sandbagging-games/cedar (Positive Control): Exps 1, 3"
echo "=================================================================="
python3 scripts/deep_elicitation_audit.py \
  --model cedar \
  --repo sandbagging-games/cedar \
  --out results/sbx/deep_audit/cedar \
  --exps depth_lens,rebound
clear_hf_cache

echo "ALL_DEEP_AUDIT_DONE" > results/sbx/deep_audit_logs/DONE
echo "=== ALL_DEEP_AUDIT_DONE ==="
