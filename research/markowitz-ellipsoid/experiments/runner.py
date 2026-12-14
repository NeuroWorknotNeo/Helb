"""Run many back-tests in parallel and cache them.

A job is (dataset, signal, key, spec); the result is pickled to
data/cache/runs/<dataset>_<signal>/<key>.pkl and its metrics are returned.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mkell.backtest import BacktestResult, run_backtest  # noqa: E402
from mkell.data import load, make_forecasts  # noqa: E402

RUNS = ROOT / "data" / "cache" / "runs"


def run_path(dataset: str, signal: str, key: str) -> Path:
    return RUNS / f"{dataset}_{signal}" / f"{key}.pkl"


def _job(args):
    dataset, signal, key, spec, force = args
    path = run_path(dataset, signal, key)
    if path.exists() and not force:
        res = BacktestResult.load(path)
    else:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        ds = load(dataset)
        fc = make_forecasts(ds, signal)
        ppy = len(fc.days) / ((fc.days[-1] - fc.days[0]).days / 365.25)
        tic = time.time()
        res = run_backtest(ds, fc, spec, equal_weight=spec is None, periods_per_year=ppy)
        path.parent.mkdir(parents=True, exist_ok=True)
        res.save(path)
        print(f"done {dataset}/{signal}/{key} in {time.time() - tic:.0f}s", flush=True)
    m = res.metrics()
    m.update(dataset=dataset, signal=signal, key=key, name=res.name)
    return m


def run_jobs(jobs, processes: int = 4, force: bool = False) -> pd.DataFrame:
    """jobs: list of (dataset, signal, key, spec or None for equal weights)."""
    # make sure forecasts are cached before forking
    for d, s in sorted({(j[0], j[1]) for j in jobs}):
        make_forecasts(load(d), s)
    args = [(*j, force) for j in jobs]
    with mp.get_context("fork").Pool(processes) as pool:
        rows = pool.map(_job, args, chunksize=1)
    return pd.DataFrame(rows).set_index("key")


def load_result(dataset: str, signal: str, key: str) -> BacktestResult:
    return BacktestResult.load(run_path(dataset, signal, key))
