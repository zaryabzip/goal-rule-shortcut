#!/bin/bash
# Local queue: QA 2x2 (restarted clean after a temp-folder collision). Then chain_q10 (prep) and chain_q11 (Exp 32) follow.
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1
sandbox-exec -f agent.sb ../mlx_venv/bin/python qwen3_8b/act2x2.py > qwen3_8b/qa.log 2>&1
echo QA_DONE
