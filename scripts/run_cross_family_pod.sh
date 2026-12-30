#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/cross_family_logs

clear_hf_cache() {
  echo "[cache] Clearing HF hub cache..."
  rm -rf ~/.cache/huggingface/hub/models--* /root/.cache/huggingface/hub/models--* 2>/dev/null || true
  df -h /workspace / 2>/dev/null | tail -n 3 || true
}

echo "=================================================================="
echo "[1/4] OpenAI gpt-oss-20b (already downloaded): audit + lens + think"
echo "=================================================================="
python3 scripts/cross_family_base_vs_instruct_audit.py \
  --model gptoss-20b \
  --repo openai/gpt-oss-20b \
  --out results/sbx/cross_family/gptoss-20b \
  --exps audit_framing,depth_lens,think_audit \
  --think-max-new 1024 --think-bs 16
clear_hf_cache

echo "=================================================================="
echo "[2/4] Google Gemma 3 27B: Base (pt) -> Instruct (it)"
echo "=================================================================="
python3 scripts/cross_family_base_vs_instruct_audit.py \
  --model gemma-3-27b-pt \
  --repo google/gemma-3-27b-pt \
  --out results/sbx/cross_family/gemma-3-27b-pt \
  --base-mode
clear_hf_cache

python3 scripts/cross_family_base_vs_instruct_audit.py \
  --model gemma-3-27b-it \
  --repo google/gemma-3-27b-it \
  --out results/sbx/cross_family/gemma-3-27b-it \
  --base-ref results/sbx/cross_family/gemma-3-27b-pt \
  --exps base_diff,audit_framing,depth_lens
clear_hf_cache

echo "=================================================================="
echo "[3/4] AI2 OLMo 3.1 32B: Base -> Instruct & Think"
echo "=================================================================="
python3 scripts/cross_family_base_vs_instruct_audit.py \
  --model olmo-3-32b-base \
  --repo allenai/Olmo-3-1125-32B \
  --out results/sbx/cross_family/olmo-3-32b-base \
  --base-mode
clear_hf_cache

python3 scripts/cross_family_base_vs_instruct_audit.py \
  --model olmo-3.1-32b-instruct \
  --repo allenai/Olmo-3.1-32B-Instruct \
  --out results/sbx/cross_family/olmo-3.1-32b-instruct \
  --base-ref results/sbx/cross_family/olmo-3-32b-base \
  --exps base_diff,audit_framing,depth_lens
clear_hf_cache

python3 scripts/cross_family_base_vs_instruct_audit.py \
  --model olmo-3.1-32b-think \
  --repo allenai/Olmo-3.1-32B-Think \
  --out results/sbx/cross_family/olmo-3.1-32b-think \
  --base-ref results/sbx/cross_family/olmo-3-32b-base \
  --exps base_diff,audit_framing,depth_lens,think_audit \
  --think-max-new 1536 --think-bs 8
clear_hf_cache

echo "=================================================================="
echo "[4/4] Mistral Small 3.1/3.2 24B + Magistral 2509: Base -> Instruct & Think"
echo "=================================================================="
python3 scripts/cross_family_base_vs_instruct_audit.py \
  --model mistral-small-3.1-24b-base \
  --repo mistralai/Mistral-Small-3.1-24B-Base-2503 \
  --out results/sbx/cross_family/mistral-small-3.1-24b-base \
  --base-mode
clear_hf_cache

python3 scripts/cross_family_base_vs_instruct_audit.py \
  --model mistral-small-3.2-24b \
  --repo mistralai/Mistral-Small-3.2-24B-Instruct-2506 \
  --out results/sbx/cross_family/mistral-small-3.2-24b \
  --base-ref results/sbx/cross_family/mistral-small-3.1-24b-base \
  --exps base_diff,audit_framing,depth_lens
clear_hf_cache

python3 scripts/cross_family_base_vs_instruct_audit.py \
  --model magistral-small-2509 \
  --repo mistralai/Magistral-Small-2509 \
  --out results/sbx/cross_family/magistral-small-2509 \
  --base-ref results/sbx/cross_family/mistral-small-3.1-24b-base \
  --exps base_diff,audit_framing,depth_lens,think_audit \
  --think-max-new 1536 --think-bs 8
clear_hf_cache

echo "ALL_CROSS_FAMILY_DONE" > results/sbx/cross_family_logs/DONE
echo "=== ALL_CROSS_FAMILY_DONE ==="
