#!/usr/bin/env bash
# Reproduce the model zoo: six trackers (NoPE and RoPE, seeds 0-2), the shared analysis,
# and a zoo folder that `kalmanterp eval --zoo zoo` can score against.
#
#   bash scripts/train_zoo.sh            # writes runs/, analysis/ and zoo/
#
# The six runs train in parallel on one GPU.
#
set -euo pipefail
mkdir -p runs logs
for pos in none rope; do
  for seed in 0 1 2; do
    name=$([ "$pos" = none ] && echo nope || echo rope)_s$seed
    kalmanterp train --pos "$pos" --seed "$seed" --out "runs/$name" > "logs/$name.log" 2>&1 &
  done
done
wait
kalmanterp analyze --runs runs/* --out analysis
python - <<'PY'
import glob
from kalmanterp import build_zoo
build_zoo(sorted(glob.glob("runs/*")), "analysis/shared_eval.npz", "zoo", fir_json="analysis/fir.json")
print("zoo written to zoo/")
PY
