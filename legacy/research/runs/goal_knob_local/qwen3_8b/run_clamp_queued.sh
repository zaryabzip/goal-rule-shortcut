#!/bin/bash
# Queue: wait until no other heavy local job runs (the standing-signal session's analyses, any MLX model job), for 2
# consecutive minutes, then run neuron_clamp.py under the sandbox. One local model job at a time (user rule).
cd "$(dirname "$0")"
busy() { pgrep -f "standing_signal|analyze_goal|footprint|mlx_venv/bin/python" | grep -v "^$$\$" | grep -q .; }
quiet=0
while [ $quiet -lt 2 ]; do
  if busy; then quiet=0; else quiet=$((quiet+1)); fi
  sleep 60
done
echo "$(date) starting neuron_clamp"
caffeinate -i sandbox-exec -f ../agent.sb ../../mlx_venv/bin/python -u neuron_clamp.py build
echo "$(date) exit $?"
