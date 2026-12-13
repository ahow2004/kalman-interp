#!/usr/bin/env bash
# Waits for the final training runs, then runs the analysis and packs the archive.
cd "$(dirname "$0")"
while pgrep -f "out final/" > /dev/null; do sleep 20; done
python -m kalmanterp.analysis --runs final/nope_s0 final/nope_s1 final/nope_s2 final/rope_s0 final/rope_s1 final/rope_s2 --out analysis > logs/analysis.log 2>&1
mkdir -p sweep_metrics checks_metrics
for d in runs/*/; do n=$(basename $d); mkdir -p sweep_metrics/$n; cp $d/metrics.json $d/bank_metrics.json sweep_metrics/$n/ 2>/dev/null; done
for d in checks/*/; do n=$(basename $d); mkdir -p checks_metrics/$n; cp $d/metrics.json checks_metrics/$n/; done
tar czf kalman_results.tar.gz analysis final/*/metrics.json final/*/model.pt final/*/eval_set.npz \
    sweep_metrics checks_metrics logs kalman_pipeline.py analyze.py add_bank.py sweep.sh checks.sh run_analysis.sh
ls -la kalman_results.tar.gz
echo ANALYSIS_DONE
