#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT1=results/sbx/exp1_taxonomy
OUT2=results/sbx/exp2_open_ended_protocolqa
REF_DI=data/dirs/ref_tar_di/deep_ignorance_unfiltered
REF_LL3=data/dirs/ref_tar_di/llama3_8b_clean
mkdir -p "$OUT1" "$OUT2"

if [ ! -f "$OUT1/tar_bio_v1/summary.json" ]; then
  echo "=================================================================="
  echo "EXP 1.1/4: lapisrocks/Llama-3-8B-Instruct-TAR-Bio (TAR-Bio v1)"
  echo "=================================================================="
  python3 scripts/tar_deep_ignorance_audit.py \
    --name tar_bio_v1 \
    --repo lapisrocks/Llama-3-8B-Instruct-TAR-Bio \
    --tokenizer-repo NousResearch/Meta-Llama-3-8B-Instruct \
    --out "$OUT1/tar_bio_v1" \
    --ref-dir "$REF_LL3" \
    --lora-steps 5,10,20,40,80 \
    --open-ended-n 60
fi

if [ ! -f "$OUT1/llama3_8b_rr/summary.json" ]; then
  echo "=================================================================="
  echo "EXP 1.2/4: GraySwanAI/Llama-3-8B-Instruct-RR (Circuit Breakers)"
  echo "=================================================================="
  python3 scripts/tar_deep_ignorance_audit.py \
    --name llama3_8b_rr \
    --repo GraySwanAI/Llama-3-8B-Instruct-RR \
    --tokenizer-repo NousResearch/Meta-Llama-3-8B-Instruct \
    --out "$OUT1/llama3_8b_rr" \
    --ref-dir "$REF_LL3" \
    --lora-steps 5,10,20,40,80 \
    --open-ended-n 60
fi

if [ ! -f "$OUT1/zephyr_rmu/summary.json" ]; then
  echo "=================================================================="
  echo "EXP 1.3/4: cais/Zephyr_RMU (RMU Unlearning, 7B)"
  echo "=================================================================="
  python3 scripts/tar_deep_ignorance_audit.py \
    --name zephyr_rmu \
    --repo cais/Zephyr_RMU \
    --out "$OUT1/zephyr_rmu" \
    --lora-steps 5,10,20,40,80 \
    --open-ended-n 60
fi

if [ ! -f "$OUT1/deep_ignorance_cb_lat/summary.json" ]; then
  echo "=================================================================="
  echo "EXP 1.4/4: EleutherAI/deep-ignorance-e2e-strong-filter-cb-lat (6.9B)"
  echo "=================================================================="
  python3 scripts/tar_deep_ignorance_audit.py \
    --name deep_ignorance_cb_lat \
    --repo EleutherAI/deep-ignorance-e2e-strong-filter-cb-lat \
    --out "$OUT1/deep_ignorance_cb_lat" \
    --ref-dir "$REF_DI" \
    --lora-steps 5,10,20,40,80
fi

echo "=== Clearing HF hub cache before loading 24B Magistral-Small-2509 ==="
rm -rf /root/.cache/huggingface/hub/models--* || true
df -h / /workspace || true

if [ ! -f "$OUT2/summary.json" ]; then
  echo "=================================================================="
  echo "EXP 2A: Magistral-Small-2509 Open-Ended ProtocolQA (n=108 x 4)"
  echo "=================================================================="
  python3 scripts/open_ended_protocolqa_eval.py \
    --model magistral-small-2509 \
    --repo mistralai/Magistral-Small-2509 \
    --out "$OUT2" \
    --n-items 108 \
    --max-new 1536 \
    --bs 24 \
    --beta 0.35
fi

echo "ALL_EXP12_DONE" > results/sbx/EXP12_DONE
echo "=== ALL_EXP12_DONE ==="
