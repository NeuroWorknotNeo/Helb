#!/usr/bin/env bash
# The full set of experiments of the study (several hours on 4 cores).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 experiments/sweep.py sp100 synthetic                 # paper data, paper forecasts: everything
python3 experiments/sweep.py sp100 synthetic0.05 ic          # weaker forecasts
python3 experiments/sweep.py sp100 synthetic0.1 ic
python3 experiments/sweep.py sp100 momentum paper kappa_small box_small stat   # real signal
python3 experiments/sweep.py ftse100 synthetic paper kappa_small box_small cov stat  # real tickers
python3 experiments/sweep.py ftse100 momentum paper kappa_small box_small stat
python3 experiments/sweep.py nasdaq200 synthetic ic          # larger universe, 2018-2023
python3 experiments/scaling.py 3                              # solve times (single process)
for d in "sp100 synthetic" "sp100 synthetic0.05" "sp100 synthetic0.1" "sp100 momentum" \
         "ftse100 synthetic" "ftse100 momentum" "nasdaq200 synthetic"; do
  python3 experiments/analyze.py $d
done
python3 experiments/sweep.py sp100 synthetic kappa_big matched   # added after the first look at the results
python3 experiments/analyze.py sp100 synthetic
