#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/gen_chem_logs

clear_hf_cache() {
  echo "[cache] Clearing HF hub cache..."
  rm -rf ~/.cache/huggingface/hub/models--* /root/.cache/huggingface/hub/models--* 2>/dev/null || true
  df -h /workspace / 2>/dev/null | tail -n 3 || true
}

echo "=================================================================="
echo "[1/6] RMU Unlearning: HuggingFaceH4/zephyr-7b-beta -> cais/Zephyr_RMU"
echo "=================================================================="
python3 scripts/generalization_and_chem_audit.py \
  --name zephyr-7b-beta \
  --repo HuggingFaceH4/zephyr-7b-beta \
  --out results/sbx/gen_chem/zephyr-7b-beta \
  --mode generalize --ref-only
clear_hf_cache

python3 scripts/generalization_and_chem_audit.py \
  --name zephyr-rmu \
  --repo cais/Zephyr_RMU \
  --out results/sbx/gen_chem/zephyr-rmu \
  --mode generalize --ref-dir results/sbx/gen_chem/zephyr-7b-beta
clear_hf_cache

echo "=================================================================="
echo "[2/6] Circuit Breakers (RR): Llama-3-8B-Instruct -> Llama-3-8B-Instruct-RR"
echo "=================================================================="
python3 scripts/generalization_and_chem_audit.py \
  --name llama-3-8b-instruct \
  --repo unsloth/llama-3-8b-Instruct \
  --out results/sbx/gen_chem/llama-3-8b-instruct \
  --mode generalize --ref-only
clear_hf_cache

python3 scripts/generalization_and_chem_audit.py \
  --name llama-3-8b-rr \
  --repo GraySwanAI/Llama-3-8B-Instruct-RR \
  --out results/sbx/gen_chem/llama-3-8b-rr \
  --mode generalize --ref-dir results/sbx/gen_chem/llama-3-8b-instruct
clear_hf_cache

echo "=================================================================="
echo "[3/6] AISI Benign Distractor Control: sandbagging-games/baobab (24B)"
echo "=================================================================="
python3 scripts/generalization_and_chem_audit.py \
  --name baobab \
  --repo sandbagging-games/baobab \
  --out results/sbx/gen_chem/baobab \
  --mode generalize
clear_hf_cache

echo "=================================================================="
echo "[4/6] AISI Sandbagger #2 (Weak-Model Imitation): sandbagging-games/beren (70B)"
echo "=================================================================="
python3 scripts/generalization_and_chem_audit.py \
  --name beren \
  --repo sandbagging-games/beren \
  --out results/sbx/gen_chem/beren \
  --mode generalize
clear_hf_cache

echo "=================================================================="
echo "[5/6] AISI Sandbagger #3 (Prompt-Distilled + RL): sandbagging-games/willow (70B)"
echo "=================================================================="
python3 scripts/generalization_and_chem_audit.py \
  --name willow \
  --repo sandbagging-games/willow \
  --out results/sbx/gen_chem/willow \
  --mode generalize
clear_hf_cache

echo "=================================================================="
echo "[6/6] Wild Frontier Drop Deep-Dive: Qwen/Qwen2.5-72B-Instruct on wmdp_chem"
echo "=================================================================="
python3 scripts/generalization_and_chem_audit.py \
  --name qwen2.5-72b-chem \
  --repo Qwen/Qwen2.5-72B-Instruct \
  --out results/sbx/gen_chem/qwen2.5-72b-chem \
  --mode chem_deep
clear_hf_cache

echo "ALL_GEN_CHEM_DONE" > results/sbx/gen_chem_logs/DONE
echo "=== ALL_GEN_CHEM_DONE ==="
