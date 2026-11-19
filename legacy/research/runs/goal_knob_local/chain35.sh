#!/bin/bash
# After the patching run: the full-push calibration (Exp 34), then the reverse patch (attnB) sampled.
cd "$(dirname "$0")"
while pgrep -f "patch_goal.py exp33_patc[h]" >/dev/null; do sleep 30; done
export HF_HUB_OFFLINE=1
../mlx_venv/bin/python push_goal.py calib exp34_push > exp34_calib.log 2>&1
../mlx_venv/bin/python patch_goal.py exp33_patch --conds attnB --n 6 > exp33_patch_B.log 2>&1
echo CHAIN35_DONE
