#!/usr/bin/env bash
# Downloads the data used in the experiments (not stored in git).
#  - S&P100 data set (74 assets, obfuscated tickers) of Boyd et al., from cvxgrp/markowitz-reference
#  - FTSE100 (64 assets) and NASDAQ (1455 assets) daily prices with real tickers, from skfolio/skfolio-datasets
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
git clone --depth 1 https://github.com/cvxgrp/markowitz-reference.git "$tmp/mr"
mkdir -p sp100
cp "$tmp/mr/data/"*.csv sp100/
git clone --depth 1 https://github.com/skfolio/skfolio-datasets.git "$tmp/sk"
cp "$tmp/sk/datasets/ftse100_dataset.csv.gz" "$tmp/sk/datasets/nasdaq_dataset.csv.gz" .
rm -rf "$tmp"
ls -la . sp100
