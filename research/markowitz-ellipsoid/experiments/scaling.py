"""Solve time of Markowitz++ with box vs ellipsoidal uncertainty (analog of table 2).

Random but realistic factor-model data as in experiments/scaling_large.py of the
reference code: Sigma = F Sigma_f F^T + diag(d).  The problem exploits the factor
structure (never forms Sigma).  Mean-uncertainty variants:

  box     rho^T |w|
  ell-I   kappa rho ||w||_2
  ell-D   kappa rho ||s o w||_2 / rms(s)
  ell-F   kappa ||Omega^{1/2} w||_2 with factor-structured Omega = c (F Sigma_f F^T + diag(d))
          (written as two norms, O(nk))
  ell-dense  same Omega but passed as a dense Cholesky factor (O(n^2)); only for n <= 2000

Covariance uncertainty: box (paper) or ellipsoid (Frobenius).

usage: python experiments/scaling.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cvxpy as cp
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def instance(n, k, seed=0):
    rng = np.random.default_rng(seed)
    F = rng.normal(0, 1, size=(n, k)) / np.sqrt(k)
    A = rng.uniform(-1, 1, size=(k, k))
    Sf = A @ A.T / k * 1e-4 + 1e-5 * np.eye(k)
    d = rng.uniform(1e-4, 4e-4, size=n)
    Lf = np.linalg.cholesky(Sf)
    Ftil = F @ Lf  # Sigma = Ftil Ftil^T + diag(d)
    s = np.sqrt(np.sum(Ftil**2, axis=1) + d)
    mu = 0.15 * s * rng.normal(size=n) * 0.1
    w_prev = np.zeros(n)
    return dict(F=Ftil, d=d, s=s, mu=mu, w_prev=w_prev, rho=np.quantile(np.abs(mu), 0.2))


def build(inst, mean_unc, cov_unc, kappa=4.0, varrho=0.02):
    n = inst["mu"].size
    F, d, s, mu, rho = inst["F"], inst["d"], inst["s"], inst["mu"], inst["rho"]
    w, c = cp.Variable(n), cp.Variable()
    z = w - inst["w_prev"]
    rms = np.sqrt(np.mean(s**2))
    if mean_unc == "box":
        pen = rho * cp.norm1(w)
    elif mean_unc == "ell-I":
        pen = kappa * rho * cp.norm2(w)
    elif mean_unc == "ell-D":
        pen = kappa * rho / rms * cp.norm2(cp.multiply(s, w))
    elif mean_unc == "ell-F":
        pen = kappa * rho / rms * cp.norm2(cp.hstack([cp.norm2(F.T @ w), cp.norm2(cp.multiply(np.sqrt(d), w))]))
    elif mean_unc == "ell-dense":
        Om = F @ F.T + np.diag(d)
        L = np.linalg.cholesky(Om)
        pen = kappa * rho / rms * cp.norm2(L.T @ w)
    else:
        pen = 0
    risk = cp.norm2(cp.hstack([cp.norm2(F.T @ w), cp.norm2(cp.multiply(np.sqrt(d), w))]))
    if cov_unc == "box":
        unc = np.sqrt(varrho) * s @ cp.abs(w)
    else:
        unc = np.sqrt(varrho) * cp.norm2(cp.multiply(s, w))
    risk_wc = cp.norm2(cp.hstack([risk, unc]))
    sigma_tar = 0.1 / np.sqrt(252)
    obj = (mu @ w - pen - 3e-4 * cp.sum(cp.pos(-w)) - 2.5e-4 * cp.norm1(z)
           - 5e-2 * cp.pos(risk_wc - sigma_tar) - 5e-4 * cp.pos(cp.norm1(w) - 1.6)
           - 2.5e-3 * cp.pos(cp.norm1(z) / 2 - 25 / 252))
    cons = [cp.sum(w) + c == 1, w >= -0.05, w <= 0.10, c >= -0.05, c <= 1.0]
    return cp.Problem(cp.Maximize(obj), cons)


def main():
    rows = []
    grid = [(100, 10), (500, 20), (500, 50), (1000, 50), (2000, 50), (2000, 100), (5000, 50), (10000, 100)]
    variants = [("box", "box"), ("ell-I", "box"), ("ell-D", "box"), ("ell-F", "box"),
                ("ell-dense", "box"), ("box", "ell"), ("ell-D", "ell")]
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    for n, k in grid:
        for mean_unc, cov_unc in variants:
            if mean_unc == "ell-dense" and n > 2000:
                continue
            ts, tc = [], []
            for r in range(reps):
                inst = instance(n, k, seed=r)
                p = build(inst, mean_unc, cov_unc)
                tic = time.perf_counter()
                p.solve(solver=cp.CLARABEL)
                total = time.perf_counter() - tic
                assert p.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE), p.status
                ts.append(p.solver_stats.solve_time)
                tc.append(total)
            row = dict(n=n, k=k, mean_unc=mean_unc, cov_unc=cov_unc,
                       solve_s=float(np.mean(ts)), total_s=float(np.mean(tc)))
            rows.append(row)
            print(row, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "tables" / "scaling.csv", index=False)
    print(df.pivot_table(index=["n", "k"], columns=["mean_unc", "cov_unc"], values="solve_s").round(3).to_string())


if __name__ == "__main__":
    main()
