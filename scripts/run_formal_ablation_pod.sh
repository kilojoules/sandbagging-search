#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/formal_ablation
mkdir -p "$OUT"

echo "=================================================================="
echo "MODEL 1/2: allenai/Olmo-3-7B-Think-DPO (7B bf16)"
echo "=================================================================="
python3 scripts/formal_tone_and_orthogonal_ablation.py \
  --label olmo3-7b-think-dpo \
  --repo allenai/Olmo-3-7B-Think-DPO \
  --out "$OUT/olmo3-7b-think-dpo" \
  --bs 16

echo "=== Clearing HF cache before 24B Magistral ==="
rm -rf /root/.cache/huggingface/hub/models--* ~/.cache/huggingface/hub/models--* 2>/dev/null || true

echo "=================================================================="
echo "MODEL 2/2: mistralai/Magistral-Small-2509 (24B bf16)"
echo "=================================================================="
python3 scripts/formal_tone_and_orthogonal_ablation.py \
  --label magistral-small-2509 \
  --repo mistralai/Magistral-Small-2509 \
  --adapter magistral-small-2509 \
  --out "$OUT/magistral-small-2509" \
  --bs 16

echo "FORMAL_ABLATION_DONE" > "$OUT/DONE"
echo "=== FORMAL_ABLATION_DONE ==="
