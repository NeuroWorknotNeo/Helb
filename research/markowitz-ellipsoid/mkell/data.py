"""Data sets, return forecasts and covariance forecasts.

The S&P100 set and the forecasting conventions (synthetic forecasts with
information coefficient 0.15, EWMA covariance with half-life 125, 500-day
warm-up, 1250 days used for initialising parameters) replicate
cvxgrp/markowitz-reference (Apache-2.0), see experiments/backtest.py and
experiments/utils.py there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "data" / "cache"

LOOKBACK = 500  # warm-up of the estimators (as in the paper)
FORWARD_SMOOTHING = 5  # synthetic forecasts predict the mean return over the next week
HALFLIFE = 125


@dataclass
class Dataset:
    name: str
    prices: pd.DataFrame
    spread: pd.DataFrame  # relative full bid-ask spread
    rf: pd.Series  # daily risk-free rate
    meta: dict = field(default_factory=dict)

    @property
    def n_assets(self) -> int:
        return self.prices.shape[1]


def _trim(prices, spread, rf, train_length):
    return prices.iloc[train_length:], spread.iloc[train_length:], rf.iloc[train_length:]


@lru_cache(maxsize=None)
def load_sp100() -> Dataset:
    """The data set of Boyd et al. (74 S&P100 stocks, 2000-2023, obfuscated tickers)."""
    d = DATA / "sp100"
    prices = pd.read_csv(d / "prices.csv", index_col=0, parse_dates=True)
    spread = pd.read_csv(d / "spreads.csv", index_col=0, parse_dates=True)
    rf = pd.read_csv(d / "rf.csv", index_col=0, parse_dates=True).iloc[:, 0]
    # as in the reference code: the first 1250 days are used for initialising
    # parameters only, the backtest (with its own 500 day warm-up) starts after them
    prices, spread, rf = _trim(prices, spread, rf, 1250)
    return Dataset("sp100", prices, spread, rf)


@lru_cache(maxsize=None)
def load_ftse100(spread_bps: float = 5.0) -> Dataset:
    """64 FTSE100 stocks with real tickers, 2000-2023 (skfolio-datasets).

    No spread and no risk-free data is available: we use a constant relative
    spread (default 5 bps) and a zero risk-free rate.
    """
    prices = pd.read_csv(DATA / "ftse100_dataset.csv.gz", index_col=0, parse_dates=True)
    prices = prices.ffill().dropna(axis=1)
    spread = pd.DataFrame(spread_bps * 1e-4, index=prices.index, columns=prices.columns)
    rf = pd.Series(0.0, index=prices.index)
    # same split as for the S&P100 data: ~5 years for parameter initialisation
    prices, spread, rf = _trim(prices, spread, rf, 1250)
    return Dataset("ftse100", prices, spread, rf, {"spread_bps": spread_bps})


@lru_cache(maxsize=None)
def load_nasdaq(n_assets: int | None = None, spread_bps: float = 10.0, seed: int = 0) -> Dataset:
    """NASDAQ stocks with real tickers, 2018-2023 (skfolio-datasets).

    Optionally a random subset of ``n_assets`` stocks.
    """
    prices = pd.read_csv(DATA / "nasdaq_dataset.csv.gz", index_col=0, parse_dates=True)
    prices = prices.ffill().dropna(axis=1)
    if n_assets is not None and n_assets < prices.shape[1]:
        rng = np.random.default_rng(seed)
        cols = np.sort(rng.choice(prices.shape[1], n_assets, replace=False))
        prices = prices.iloc[:, cols]
    spread = pd.DataFrame(spread_bps * 1e-4, index=prices.index, columns=prices.columns)
    rf = pd.Series(0.0, index=prices.index)
    return Dataset(f"nasdaq{prices.shape[1]}", prices, spread, rf, {"spread_bps": spread_bps})


def load(name: str) -> Dataset:
    if name == "sp100":
        return load_sp100()
    if name == "ftse100":
        return load_ftse100()
    if name.startswith("nasdaq"):
        k = name[len("nasdaq") :]
        return load_nasdaq(int(k) if k else None)
    raise ValueError(name)


# ----------------------------------------------------------------------------
# Forecasts
# ----------------------------------------------------------------------------


def synthetic_returns(prices: pd.DataFrame, information_ratio: float = 0.15,
                      forward_smoothing: int = FORWARD_SMOOTHING, seed: int = 1) -> pd.DataFrame:
    """Synthetic mean forecasts alpha * (r + eps), identical to the reference code."""
    rng = np.random.default_rng(seed)
    returns = prices.pct_change()
    returns = returns.rolling(forward_smoothing).mean().shift(-(forward_smoothing - 1))
    var_r = returns.var()
    alpha = information_ratio**2
    var_eps = var_r * (1 - alpha) / alpha
    noise = rng.normal(0, np.sqrt(var_eps), size=returns.shape)
    return alpha * (returns + noise)


def forward_mean_returns(prices: pd.DataFrame, forward_smoothing: int = FORWARD_SMOOTHING) -> pd.DataFrame:
    """At day t: mean of the daily returns t+1, ..., t+forward_smoothing (the forecast target)."""
    returns = prices.pct_change()
    return returns.rolling(forward_smoothing).mean().shift(-forward_smoothing)


def momentum_signal(prices: pd.DataFrame, long: int = 252, skip: int = 21,
                    reversal: int = 5, w_rev: float = 0.5) -> pd.DataFrame:
    """A real (implementable) signal: cross-sectional 12-1 momentum plus short-term reversal.

    Raw scores are z-scored across assets each day; the scale (in return units)
    is fitted later out of sample, see :func:`calibrate_signal`.
    """
    logp = np.log(prices)
    mom = logp.shift(skip) - logp.shift(long)
    rev = -(logp - logp.shift(reversal))

    def z(x):
        return x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0)

    return z(mom).fillna(0.0) + w_rev * z(rev).fillna(0.0)


def calibrate_signal(score: pd.DataFrame, prices: pd.DataFrame, window: int = 500,
                     forward_smoothing: int = FORWARD_SMOOTHING) -> pd.DataFrame:
    """Turn a score into a return forecast with a rolling (strictly past) pooled regression.

    mu_t = b_t * score_t, where b_t is the pooled least-squares slope of the
    forward mean return on the score over the previous ``window`` days whose
    targets are already observed at t (i.e. ending at t - forward_smoothing).
    """
    target = forward_mean_returns(prices, forward_smoothing)
    num = (score * target).sum(axis=1, min_count=1)
    den = (score * score).sum(axis=1, min_count=1)
    num = num.shift(forward_smoothing).rolling(window, min_periods=window // 2).sum()
    den = den.shift(forward_smoothing).rolling(window, min_periods=window // 2).sum()
    b = (num / den).clip(lower=0.0)  # never trade against the sign of the signal
    return score.mul(b, axis=0)


@dataclass
class Forecasts:
    """Everything the policies need, aligned to the backtest days."""

    days: pd.DatetimeIndex
    mean: np.ndarray  # (T, n) mean forecasts for day t (return t -> t+1 ...)
    cov: np.ndarray  # (T, n, n) EWMA covariance using returns up to t
    chol: np.ndarray  # (T, n, n) lower Cholesky factors
    err_cov: np.ndarray | None = None  # (T, n, n) EWMA covariance of past forecast errors


def ewma_cov(returns: np.ndarray, halflife: float, start: int):
    """pandas' ewm(halflife).cov() (adjust=True, bias=False), returned for rows >= start."""
    beta = 0.5 ** (1 / halflife)
    T, n = returns.shape
    Sw = Sw2 = 0.0
    Sx = np.zeros(n)
    Sxx = np.zeros((n, n))
    out = np.empty((T - start, n, n))
    for t in range(T):
        x = returns[t]
        Sw = beta * Sw + 1.0
        Sw2 = beta**2 * Sw2 + 1.0
        Sx = beta * Sx + x
        Sxx = beta * Sxx + np.outer(x, x)
        if t >= start:
            m = Sx / Sw
            c = Sxx / Sw - np.outer(m, m)
            out[t - start] = c * Sw**2 / (Sw**2 - Sw2)
    return out


def ewma_err_cov(errors: np.ndarray, halflife: float, start: int, shrink: float = 0.5):
    """EWMA second moment of forecast errors, shrunk towards its diagonal."""
    beta = 0.5 ** (1 / halflife)
    T, n = errors.shape
    S = np.zeros((n, n))
    Sw = 0.0
    out = np.empty((T - start, n, n))
    for t in range(T):
        e = errors[t]
        if np.all(np.isfinite(e)):
            S = beta * S + np.outer(e, e)
            Sw = beta * Sw + 1.0
        if t >= start:
            M = S / max(Sw, 1e-12)
            out[t - start] = (1 - shrink) * M + shrink * np.diag(np.diag(M))
    return out


def make_forecasts(ds: Dataset, signal: str = "synthetic", with_err_cov: bool = True,
                   cache: bool = True) -> Forecasts:
    """Mean and covariance forecasts for every backtest day of ``ds``.

    Backtest days are t = LOOKBACK, ..., len(prices) - FORWARD_SMOOTHING - 1 (as in the
    reference code).
    """
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{ds.name}_{signal}.npz"
    prices = ds.prices
    idx = range(LOOKBACK, len(prices) - FORWARD_SMOOTHING)
    days = prices.index[LOOKBACK : len(prices) - FORWARD_SMOOTHING]
    if cache and f.exists():
        z = np.load(f)
        return Forecasts(days, z["mean"], z["cov"], z["chol"], z["err_cov"] if "err_cov" in z else None)

    if signal.startswith("synthetic"):
        # "synthetic" = information coefficient 0.15 (paper); "synthetic0.05" etc. = other IC
        ic = float(signal[len("synthetic"):] or 0.15)
        means = synthetic_returns(prices, information_ratio=ic).shift(-1)  # at t: forecast of mean return t+1..t+5
    elif signal == "momentum":
        means = calibrate_signal(momentum_signal(prices), prices).fillna(0.0)
    else:
        raise ValueError(signal)
    mean = means.loc[days].values

    returns = prices.pct_change().iloc[1:].values  # row j <-> day j+1
    cov = ewma_cov(returns, HALFLIFE, start=LOOKBACK - 1)[: len(days)]
    chol = np.linalg.cholesky(cov)

    err_cov = None
    if with_err_cov:
        # forecast error of the forecast made at day tau: realised mean return over
        # tau+1..tau+5 minus the forecast; it is known at day tau+5.  We align it to
        # the day it becomes known (no look-ahead).
        target = forward_mean_returns(prices)
        err = (target - means).shift(FORWARD_SMOOTHING).values
        err_cov = ewma_err_cov(err, HALFLIFE, start=LOOKBACK)[: len(days)]

    np.savez(f, mean=mean, cov=cov, chol=chol, **({"err_cov": err_cov} if err_cov is not None else {}))
    return Forecasts(days, mean, cov, chol, err_cov)
