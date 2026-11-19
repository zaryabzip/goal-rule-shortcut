#!/bin/bash
# Push a kernel as soon as a GPU slot is free (retries every 2 min), then wait for it.  grsx_chain.sh <dir> <slug>
K=<research repo>/runs/kaggle_venv/bin/kaggle
cd <research repo>/runs/kaggle
for i in $(seq 1 240); do
  r=$($K kernels push -p "$1" --accelerator NvidiaTeslaT4 2>&1 | tail -1); echo "$(date +%H:%M) push: $r"
  echo "$r" | grep -q "successfully pushed" && break
  sleep 120
done
bash wait_kernel.sh "$2" "$1/out"
