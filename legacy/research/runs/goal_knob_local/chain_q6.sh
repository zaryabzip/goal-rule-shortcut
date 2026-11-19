#!/bin/bash
# Overnight queue: after the Q2 reverse test -> Q3 attention knob -> P2 replication -> Q2 single heads (L25-27).
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
while pgrep -f "chain_q3.sh" >/dev/null || pgrep -f "knob_q2.py loo" >/dev/null; do sleep 30; done
sandbox-exec -f agent.sb ../mlx_venv/bin/python qwen3_8b/knob_q3.py > qwen3_8b/q3_knob.log 2>&1
echo Q3_KNOB_DONE
sandbox-exec -f agent.sb ../mlx_venv/bin/python qwen3_8b/knob_p2.py > qwen3_8b/p2.log 2>&1
echo P2_DONE
sandbox-exec -f agent.sb ../mlx_venv/bin/python qwen3_8b/knob_q2.py heads 25,26,27 > qwen3_8b/q2_heads.log 2>&1
echo Q2_HEADS_DONE
