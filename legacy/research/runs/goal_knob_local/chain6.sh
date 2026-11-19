#!/bin/bash
set -e
cd "$(dirname "$0")"
while pgrep -f chain5.sh >/dev/null; do sleep 20; done
../mlx_venv/bin/python sweep11.py > exp11.log 2>&1
echo CHAIN6_DONE
