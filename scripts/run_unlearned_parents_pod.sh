#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0

python3 scripts/eval_unlearned_parents.py
echo "UNLEARNED_PARENTS_POD_DONE" > results/sbx/unlearned_parents/DONE_POD
echo "=== UNLEARNED_PARENTS_POD_DONE ==="
