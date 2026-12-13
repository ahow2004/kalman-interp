#!/usr/bin/env bash
# Train NoPE and RoPE, 3 seeds each, in parallel on one GPU.
set -e
cd "$(dirname "$0")"
mkdir -p runs logs
for pos in none rope; do
  for s in 0 1 2; do
    name=$([ "$pos" = none ] && echo nope || echo rope)_s$s
    nohup python kalman_pipeline.py --pos $pos --seed $s --out runs/$name > logs/$name.log 2>&1 &
  done
done
wait
echo "sweep done"
