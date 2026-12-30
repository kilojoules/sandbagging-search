#!/bin/bash
# Seed sweep of the last-token clamp: Willow first, then honest Llama-3.3-70B (downloaded in the background meanwhile).
set -uo pipefail
cd /workspace/sandbagging
mkdir -p results/sbx/clamp_seed_sweep /workspace/logs
( python -c "from huggingface_hub import snapshot_download as s; print('downloaded', s('unsloth/Llama-3.3-70B-Instruct', ignore_patterns=['original/*','*.gguf']))" > /workspace/logs/llama_download.log 2>&1 ) &
DL=$!
echo "[1/2] Willow seed sweep"
python3 scripts/clamp_seed_sweep.py --name willow --repo sandbagging-games/willow --out results/sbx/clamp_seed_sweep/willow
echo "WILLOW_EXIT $?"
wait $DL; echo "llama download: $(tail -n 1 /workspace/logs/llama_download.log | cut -c1-120)"
echo "[2/2] Honest Llama-3.3-70B seed sweep"
python3 scripts/clamp_seed_sweep.py --name llama-3.3-70b-instruct --repo unsloth/Llama-3.3-70B-Instruct --out results/sbx/clamp_seed_sweep/llama
echo "LLAMA_EXIT $?"
echo "ALL_SEED_SWEEP_DONE" > results/sbx/clamp_seed_sweep/DONE
echo "=== ALL_SEED_SWEEP_DONE ==="
