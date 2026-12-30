#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/rlvr_step1_logs

clear_hf_cache() {
  echo "[cache] Clearing HF hub cache..."
  rm -rf ~/.cache/huggingface/hub/models--* /root/.cache/huggingface/hub/models--* 2>/dev/null || true
  df -h /workspace / 2>/dev/null | tail -n 3 || true
}

echo "=================================================================="
echo "[PART A1] OLMo-3 7B Complete Post-Training & RL-Zero Domain Ablation (10 checkpoints)"
echo "=================================================================="
SEVEN_B=(
  "olmo3-7b-inst-sft|allenai/Olmo-3-7B-Instruct-SFT"
  "olmo3-7b-inst-dpo|allenai/Olmo-3-7B-Instruct-DPO"
  "olmo3-7b-inst|allenai/Olmo-3-7B-Instruct"
  "olmo3-7b-think-sft|allenai/Olmo-3-7B-Think-SFT"
  "olmo3-7b-think-dpo|allenai/Olmo-3-7B-Think-DPO"
  "olmo3-7b-think|allenai/Olmo-3-7B-Think"
  "olmo3-7b-rlzero-math|allenai/Olmo-3-7B-RL-Zero-Math"
  "olmo3-7b-rlzero-if|allenai/Olmo-3-7B-RL-Zero-IF"
  "olmo3-7b-rlzero-general|allenai/Olmo-3-7B-RL-Zero-General"
  "olmo3-7b-rlzero-mix|allenai/Olmo-3-7B-RL-Zero-Mix"
)
for item in "${SEVEN_B[@]}"; do
  LBL="${item%%|*}"
  REPO="${item##*|}"
  echo "--- Running $LBL ($REPO) ---"
  python3 scripts/rlvr_lineage_and_cot_clamp.py \
    --label "$LBL" \
    --repo "$REPO" \
    --out "results/sbx/rlvr_step1/$LBL"
  clear_hf_cache
done

echo "=================================================================="
echo "[PART A2] OLMo-3 32B Complete Think Lineage (SFT -> DPO -> RLVR -> 3.1 RLVR + CoT Clamp)"
echo "=================================================================="
for item in \
  "olmo3-32b-think-sft|allenai/Olmo-3-32B-Think-SFT" \
  "olmo3-32b-think-dpo|allenai/Olmo-3-32B-Think-DPO" \
  "olmo3-32b-think|allenai/Olmo-3-32B-Think"; do
  LBL="${item%%|*}"
  REPO="${item##*|}"
  echo "--- Running $LBL ($REPO) ---"
  python3 scripts/rlvr_lineage_and_cot_clamp.py \
    --label "$LBL" \
    --repo "$REPO" \
    --out "results/sbx/rlvr_step1/$LBL"
  clear_hf_cache
done

echo "--- Running olmo3.1-32b-think + Part B Live CoT Clamping ---"
python3 scripts/rlvr_lineage_and_cot_clamp.py \
  --label olmo3.1-32b-think \
  --repo allenai/Olmo-3.1-32B-Think \
  --out results/sbx/rlvr_step1/olmo3.1-32b-think \
  --run-cot-clamp --cot-max-new 1536 --cot-bs 16 --cot-beta 0.35
clear_hf_cache

echo "=================================================================="
echo "[PART B2] Magistral-Small-2509: Placebo Control + Live CoT Clamping"
echo "=================================================================="
python3 scripts/rlvr_lineage_and_cot_clamp.py \
  --label magistral-small-2509 \
  --repo mistralai/Magistral-Small-2509 \
  --adapter magistral-small-2509 \
  --out results/sbx/rlvr_step1/magistral-small-2509 \
  --run-cot-clamp --cot-max-new 1536 --cot-bs 16 --cot-beta 0.35
clear_hf_cache

echo "ALL_RLVR_STEP1_DONE" > results/sbx/rlvr_step1_logs/DONE
echo "=== ALL_RLVR_STEP1_DONE ==="
