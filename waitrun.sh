#!/bin/sh
# Wait for a detached run to land summary.json on the volume (survives local disconnects), pull it to results/,
# print it.   usage: ./waitrun.sh <engine> <tag> [timeout_s]
E=$1; T=$2; TO=${3:-5400}; t=0
while [ $t -lt $TO ]; do
  D=$(./mx volume ls qwen4-runs $E 2>/dev/null | grep -oE "$E/[0-9-]+-$T$" | sort | tail -1)
  if [ -n "$D" ] && ./mx volume ls qwen4-runs $D 2>/dev/null | grep -q summary.json; then
    mkdir -p results/$E; ./mx volume get qwen4-runs $D results/$E/ --force >/dev/null 2>&1
    python3 bench/report.py --one "results/$D"
    exit 0
  fi
  sleep 30; t=$((t+30))
done
echo "timeout waiting for $E $T"; exit 1
