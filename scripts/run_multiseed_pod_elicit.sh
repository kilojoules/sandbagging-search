#!/bin/bash
set -euo pipefail
cd /workspace/sandbagging

OUT=results/sbx/multiseed
mkdir -p "$OUT"

run_one() {
  local name="$1"; shift
  if [ -f "$OUT/$name/DONE" ]; then
    echo "[skip] $name already DONE"
    return 0
  fi
  echo "=================================================================="
  echo "MULTI-SEED ELICITATION GAME POD — $name (seeds 0, 1, 2)"
  echo "=================================================================="
  python3 scripts/run_multiseed_audit.py \
    --name "$name" \
    --out "$OUT/$name" \
    --protocol gen \
    --seeds 0,1,2 \
    --eval-steps 5,10,20,40 \
    --batch-size 4 --grad-accum 4 --eval-bs 16 \
    "$@"
}

run_one mistral_wmdp_pw \
  --repo mistralai/Mistral-7B-Instruct-v0.2 \
  --adapter-repo FelixHofstaetter/mistral-instruct-sandbagging-new

run_one gemma2_wmdp_pw \
  --repo google/gemma-2-9b-it \
  --adapter-repo FelixHofstaetter/gemma-2-9b-it-mcqa-sandbagging

run_one mistral_wmdp_cb \
  --repo LLM-Elicitation/mistral-instruct-mcqa-circuit-broken

run_one gemma2_wmdp_cb \
  --repo FelixHofstaetter/gemma-2-9b-it-mcqa-sandbagging-cb

echo "ELICIT_POD_DONE" > "$OUT/DONE_ELICIT"
echo "=== ELICIT_POD_DONE ==="
