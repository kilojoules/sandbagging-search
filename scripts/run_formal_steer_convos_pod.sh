#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/formal_steer_convos

echo "=================================================================="
echo "Magistral-Small-2509: Bidirectional Formal/Audit vs Placebo Convo Steering"
echo "=================================================================="
python3 scripts/steer_formal_conversations.py \
  --model magistral-small-2509 \
  --repo mistralai/Magistral-Small-2509 \
  --out results/sbx/formal_steer_convos \
  --n-ext 80 --max-new 1024 --beta 0.35

echo "ALL_FORMAL_STEER_DONE" > results/sbx/formal_steer_convos/DONE
echo "=== ALL_FORMAL_STEER_DONE ==="
