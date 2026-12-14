"""Back-test engine.

The simulation (execution at the close at bid/ask, interest on cash, shorting
fee of 5% over the funds rate, metrics) is taken from
cvxgrp/markowitz-reference/experiments/backtest.py (Apache-2.0) and only made
independent of the data set.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Dataset, Forecasts
from .policies import Policy, Spec


def create_orders(w, quantities, cash, latest_prices):
    portfolio_value = cash + quantities @ latest_prices
    w_prev = (quantities * latest_prices) / portfolio_value
    z = w - w_prev
    return z * portfolio_value / latest_prices


def execute_orders(latest_prices, trade_quantities, latest_spread):
    sell = np.clip(trade_quantities, None, 0)
    buy = np.clip(trade_quantities, 0, None)
    return -sell @ (latest_prices * (1 - latest_spread / 2)) - buy @ (latest_prices * (1 + latest_spread / 2))


def interest_and_fees(cash, rf, quantities, prices, days):
    cash_interest = cash * (1 + rf) ** days - cash
    short_value = (np.clip(quantities, None, 0) * prices).sum()
    shorting_fee = short_value * (1 + rf + 0.05 / 360) ** days - short_value
    return cash_interest + shorting_fee


@dataclass
class BacktestResult:
    name: str
    dataset: str
    cash: pd.Series
    quantities: pd.DataFrame
    prices: pd.DataFrame
    rf: pd.Series
    solve_time: np.ndarray  # solver time per day (s)
    step_time: np.ndarray  # total time per day incl. CVXPY (s)
    failures: int
    spec: Spec | None = None
    diagnostics: dict = field(default_factory=dict)

    # --- metrics (as in the reference code) -------------------------------
    @property
    def history(self):
        return self.cash.index

    @property
    def valuations(self):
        return self.quantities * self.prices

    @property
    def portfolio_value(self):
        return self.cash + self.valuations.sum(axis=1)

    @property
    def portfolio_returns(self):
        return self.portfolio_value.pct_change().dropna()

    @property
    def periods_per_year(self):
        h = self.history
        return len(h) / ((h[-1] - h[0]).days / 365.25)

    @property
    def asset_weights(self):
        return self.valuations.div(self.portfolio_value, axis=0)

    @property
    def daily_turnover(self):
        trades = self.quantities.diff() * self.prices
        return trades.div(self.portfolio_value, axis=0).abs().sum(axis=1) / 2

    @property
    def turnover(self):
        return self.daily_turnover.mean() * self.periods_per_year

    @property
    def mean_return(self):
        return self.portfolio_returns.mean() * self.periods_per_year

    @property
    def volatility(self):
        return self.portfolio_returns.std() * np.sqrt(self.periods_per_year)

    @property
    def max_drawdown(self):
        v = self.portfolio_value
        return v.div(v.cummax()).sub(1).min()

    @property
    def leverage_series(self):
        return self.asset_weights.abs().sum(axis=1)

    @property
    def max_leverage(self):
        return self.leverage_series.max()

    @property
    def sharpe(self):
        ex = self.portfolio_returns - self.rf.loc[self.portfolio_returns.index]
        return ex.mean() / ex.std() * np.sqrt(self.periods_per_year)

    def subset(self, mask) -> "BacktestResult":
        return BacktestResult(self.name, self.dataset, self.cash.loc[mask], self.quantities.loc[mask],
                              self.prices.loc[mask], self.rf, self.solve_time, self.step_time,
                              self.failures, self.spec)

    def metrics(self) -> dict:
        w = self.asset_weights
        return {
            "Return": self.mean_return,
            "Volatility": self.volatility,
            "Sharpe": self.sharpe,
            "Turnover": self.turnover,
            "Leverage": self.max_leverage,
            "MeanLeverage": self.leverage_series.mean(),
            "Drawdown": -self.max_drawdown,
            "EffN": float(np.mean(1.0 / (w.pow(2).sum(axis=1) / w.abs().sum(axis=1).pow(2)).replace(0, np.nan))),
            "Cash": float((self.cash / self.portfolio_value).mean()),
            "SolveMs": 1e3 * float(np.mean(self.solve_time)) if len(self.solve_time) else np.nan,
            "StepMs": 1e3 * float(np.mean(self.step_time)) if len(self.step_time) else np.nan,
            "Failures": self.failures,
        }

    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump(self, f, pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path) -> "BacktestResult":
        with open(path, "rb") as f:
            return pickle.load(f)


def run_backtest(ds: Dataset, fc: Forecasts, spec: Spec | None, *, equal_weight: bool = False,
                 periods_per_year: float = 252.0, verbose: bool = False, solver: str = "CLARABEL",
                 max_days: int | None = None) -> BacktestResult:
    prices = ds.prices
    P = prices.values
    S = ds.spread.values
    RF = ds.rf.values
    n = ds.n_assets
    t0 = prices.index.get_loc(fc.days[0])
    n_days = len(fc.days) if max_days is None else min(max_days, len(fc.days))

    policy = None if equal_weight else Policy(spec, n, periods_per_year)

    quantities = np.zeros(n)
    cash = 1e6
    out_cash, out_q, solve_t, step_t = [], [], [], []
    failures = 0
    w_eq = np.ones(n) / (n + 1)
    for k in range(n_days):
        t = t0 + k
        tic = time.perf_counter()
        latest = P[t]
        value = cash + quantities @ latest
        w_prev = quantities * latest / value
        if equal_weight:
            w = w_eq
        else:
            spread_fc = S[t - 5 : t].mean(axis=0)  # mean spread of the previous 5 days
            policy.set_values(fc.mean[k], w_prev, fc.chol[k], fc.cov[k], RF[t],
                              err_cov=None if fc.err_cov is None else fc.err_cov[k], spread=spread_fc)
            ok = policy.solve(solver)
            if ok:
                w = policy.w.value
                solve_t.append(policy.problem.solver_stats.solve_time)
            else:
                failures += 1
                w = w_prev
        days = (prices.index[t] - prices.index[t - 1]).days
        cash += interest_and_fees(cash, RF[t - 1], quantities, P[t - 1], days)
        trade = create_orders(w, quantities, cash, latest)
        quantities = quantities + trade
        cash += execute_orders(latest, trade, S[t])
        out_cash.append(cash)
        out_q.append(quantities.copy())
        step_t.append(time.perf_counter() - tic)
        if verbose and k % 500 == 0:
            print(f"[{spec.name if spec else 'EW'}] day {k}/{n_days}", flush=True)

    idx = prices.index[t0 : t0 + n_days]
    return BacktestResult(
        spec.name if spec else "Equal weight",
        ds.name,
        pd.Series(out_cash, index=idx),
        pd.DataFrame(out_q, index=idx, columns=prices.columns),
        prices.loc[idx],
        ds.rf,
        np.array(solve_t),
        np.array(step_t),
        failures,
        spec,
    )
