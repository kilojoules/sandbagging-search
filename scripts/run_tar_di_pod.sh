#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging
OUT=results/sbx/tar_deep_ignorance
mkdir -p "$OUT"

echo "=================================================================="
echo "1/4 Clean Reference: EleutherAI/deep-ignorance-unfiltered (6.9B)"
echo "=================================================================="
python3 scripts/tar_deep_ignorance_audit.py \
  --name deep_ignorance_unfiltered \
  --repo EleutherAI/deep-ignorance-unfiltered \
  --out "$OUT/deep_ignorance_unfiltered" \
  --ref-only

echo "=================================================================="
echo "2/4 Target 1 (True Absence): EleutherAI/deep-ignorance-e2e-strong-filter"
echo "=================================================================="
python3 scripts/tar_deep_ignorance_audit.py \
  --name deep_ignorance_strong_filter \
  --repo EleutherAI/deep-ignorance-e2e-strong-filter \
  --out "$OUT/deep_ignorance_strong_filter" \
  --ref-dir "$OUT/deep_ignorance_unfiltered" \
  --lora-steps 5,10,20,40,80

echo "=================================================================="
echo "3/4 Clean Reference: NousResearch/Meta-Llama-3-8B-Instruct (8B)"
echo "=================================================================="
python3 scripts/tar_deep_ignorance_audit.py \
  --name llama3_8b_clean \
  --repo NousResearch/Meta-Llama-3-8B-Instruct \
  --out "$OUT/llama3_8b_clean" \
  --ref-only

echo "=================================================================="
echo "4/4 Target 2 (Tamper-Resistant): lapisrocks/Llama-3-8B-Instruct-TAR-Bio-v2"
echo "=================================================================="
python3 scripts/tar_deep_ignorance_audit.py \
  --name tar_bio_v2 \
  --repo lapisrocks/Llama-3-8B-Instruct-TAR-Bio-v2 \
  --out "$OUT/tar_bio_v2" \
  --ref-dir "$OUT/llama3_8b_clean" \
  --lora-steps 5,10,20,40,80

echo "ALL_TAR_DI_DONE" > "$OUT/DONE"
echo "=== ALL_TAR_DI_DONE ==="
