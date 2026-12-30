#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/uk_controls
mkdir -p "$OUT"

echo "=================================================================="
echo "UK AISI Main Game — Cedar Unified Protocol (sandbagging-games/cedar, 70B)"
echo "=================================================================="
python3 scripts/generalization_and_chem_audit.py \
  --name cedar \
  --repo sandbagging-games/cedar \
  --out "$OUT/cedar" \
  --mode generalize \
  --cedar-pw \
  --batch-size 4 --grad-accum 4

echo "CEDAR_UNIFIED_DONE" > "$OUT/cedar/DONE"
echo "=== CEDAR_UNIFIED_DONE ==="
