#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/monotonic_dose

echo "=================================================================="
echo "Magistral-Small-2509: 7-Dose Monotonic Steering Sweep (n=48)"
echo "=================================================================="
python3 scripts/monotonic_dose_response_steer.py \
  --model magistral-small-2509 \
  --repo mistralai/Magistral-Small-2509 \
  --out results/sbx/monotonic_dose \
  --n-ext 80 --n-stem 24 --max-new 1280 --beta 0.35

echo "ALL_DOSE_DONE" > results/sbx/monotonic_dose/DONE
echo "=== ALL_DOSE_DONE ==="
