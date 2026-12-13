#!/usr/bin/env bash
# Training checks on RoPE seed 0. Waits for sweep.sh to finish, then runs all in parallel.
cd "$(dirname "$0")"
while pgrep -f sweep.sh > /dev/null; do sleep 20; done
mkdir -p checks logs
run() { name=$1; shift; nohup python kalman_pipeline.py --pos rope --seed 0 "$@" --out checks/$name > logs/check_$name.log 2>&1 & }
run base
run lr1e-4  --lr 1e-4
run lr1e-3  --lr 1e-3
run d256    --d 256
run steps40k --steps 40000
run clip5   --clip 5.0
wait
echo "checks done"
