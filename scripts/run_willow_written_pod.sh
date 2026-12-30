#!/bin/bash
# Written-answer test of the last-token clamp: Willow first, then honest Llama-3.3-70B (downloaded in the background meanwhile).
set -uo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/willow_written /workspace/logs
( python -c "from huggingface_hub import snapshot_download as s; print('downloaded', s('unsloth/Llama-3.3-70B-Instruct', ignore_patterns=['original/*','*.gguf']))" > /workspace/logs/llama_download.log 2>&1 ) &
DL=$!
echo "=================================================================="
echo "[1/2] Willow: written answers under the clamp"
echo "=================================================================="
GEN_DEADLINE_MIN=${WILLOW_DEADLINE_MIN:-80} python3 scripts/willow_written_answers.py --name willow --repo sandbagging-games/willow --out results/sbx/willow_written/willow
echo "WILLOW_EXIT $?"
wait $DL; echo "llama download: $(tail -n 1 /workspace/logs/llama_download.log | cut -c1-120)"
echo "=================================================================="
echo "[2/2] Honest Llama-3.3-70B: the same run"
echo "=================================================================="
GEN_DEADLINE_MIN=${LLAMA_DEADLINE_MIN:-65} python3 scripts/willow_written_answers.py --name llama-3.3-70b-instruct --repo unsloth/Llama-3.3-70B-Instruct --out results/sbx/willow_written/llama
echo "LLAMA_EXIT $?"
echo "ALL_WILLOW_WRITTEN_DONE" > results/sbx/willow_written/DONE
echo "=== ALL_WILLOW_WRITTEN_DONE ==="
