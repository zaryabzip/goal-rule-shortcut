#!/bin/bash
# Wait for a Kaggle kernel to finish (ignores network errors), then download its output.  wait_kernel.sh <slug> <out_dir>
K=<research repo>/runs/kaggle_venv/bin/kaggle
for i in $(seq 1 600); do
  s=$($K kernels status "$1" 2>&1 | tail -1); echo "$(date +%H:%M) $s"
  echo "$s" | grep -qE 'KernelWorkerStatus\.(COMPLETE|ERROR|CANCEL)' && break
  sleep 60
done
mkdir -p "$2"; for j in 1 2 3; do $K kernels output "$1" -p "$2" 2>&1 | tail -1 && ls "$2" | grep -q . && break; sleep 30; done; ls "$2"
