#!/bin/bash
# Exp 33b (Qwen3.5 attention vs DeltaNet, everything after the sentence recomputed), then resume Exp 32 (chain_q11).
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
sandbox-exec -f agent.sb ../mlx_venv/bin/python -u patch_recompute.py exp33b_recompute > exp33b_recompute.log 2>&1
echo EXP33B_DONE
./chain_q11.sh
