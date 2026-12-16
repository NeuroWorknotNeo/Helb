"""All back-tests of the study for one data set / signal.

Contexts in which the uncertainty set is varied:
  R  - "Robust" row of table 1 in the paper: basic Markowitz + mean uncertainty
       + covariance uncertainty (varrho = 0.02), hard risk limit, no other limits;
  M  - Markowitz++ (all limits, costs, soft risk/leverage/turnover).

usage: python experiments/sweep.py <dataset> <signal> [groups...]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from mkell.policies import paper_specs  # noqa: E402
from mkell.uncertainty import kappa_equal_volume, kappa_portfolio  # noqa: E402
from runner import run_jobs  # noqa: E402

KAPPAS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
RHO_MULTS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
VARRHOS = [0.005, 0.02, 0.08, 0.32, 1.28]
SHAPES = ["I", "D", "S", "E"]
STAT_P = [0.6, 0.8, 0.95]


def contexts():
    sp = paper_specs()
    return {"R": sp["robust_box"], "M": sp["mpp_box"]}


def ell(spec, shape, kappa, **kw):
    return spec.with_(mean_unc="ell", shape=shape, kappa=kappa, **kw)


def jobs_for(dataset: str, signal: str, groups: list[str], n: int):
    sp = paper_specs()
    ctx = contexts()
    J = []

    def add(key, spec):
        J.append((dataset, signal, key, spec))

    if "paper" in groups:
        add("ew", None)
        for k, s in sp.items():
            add(k, s)
        add("robust_nomean", ctx["R"].with_(name="Robust (cov only)", mean_unc=None))
        add("mpp_nomean", ctx["M"].with_(name="Markowitz++ (no mean unc.)", mean_unc=None))
        add("mpp_nounc", ctx["M"].with_(name="Markowitz++ (no unc.)", mean_unc=None, cov_unc=None))
    if "kappa" in groups:
        for c, base in ctx.items():
            for shape in SHAPES:
                for k in KAPPAS + [round(kappa_equal_volume(n), 2)]:
                    add(f"{c}_ell_{shape}_k{k:g}",
                        ell(base, shape, k, name=f"{c} ell-{shape} kappa={k:g}"))
    if "kappa_small" in groups:
        for c, base in ctx.items():
            for shape in SHAPES:
                for k in [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]:
                    add(f"{c}_ell_{shape}_k{k:g}",
                        ell(base, shape, k, name=f"{c} ell-{shape} kappa={k:g}"))
    if "box_small" in groups:
        for c, base in ctx.items():
            for m in [0.5, 1.0, 2.0, 4.0, 8.0]:
                add(f"{c}_box_m{m:g}", base.with_(name=f"{c} box rho x{m:g}", rho_mult=m))
    if "ic" in groups:  # a compact set for the forecast-quality experiment
        for c, base in ctx.items():
            add(f"{c}_nomean", base.with_(name=f"{c} no mean unc.", mean_unc=None))
            for m in [1.0, 4.0]:
                add(f"{c}_box_m{m:g}", base.with_(name=f"{c} box rho x{m:g}", rho_mult=m))
            for shape in ["I", "D", "S"]:
                for k in [1.0, 4.0, 16.0]:
                    add(f"{c}_ell_{shape}_k{k:g}", ell(base, shape, k, name=f"{c} ell-{shape} kappa={k:g}"))
        add("ew", None)
        add("basic", sp["basic"])
    if "kappa_big" in groups:  # the best kappa of shapes I and D in context R is at the edge of the grid
        for c, base in ctx.items():
            for shape in ["I", "D"]:
                for k in [48.0, 64.0]:
                    add(f"{c}_ell_{shape}_k{k:g}", ell(base, shape, k, name=f"{c} ell-{shape} kappa={k:g}"))
    if "matched" in groups:  # compare at (roughly) equal realised risk: prefix rm_ keeps them out of the families
        for c, base in ctx.items():
            for m in [1.0, 2.0, 4.0]:
                for r in [0.05, 0.06]:
                    add(f"{c}_rm_box_m{m:g}_r{r:g}",
                        base.with_(name=f"{c} box rho x{m:g}, risk target {r:.0%}", rho_mult=m, risk_annual=r))
            for shape in ["I", "D"]:
                for k in [8.0, 16.0]:
                    for r in [0.15, 0.20]:
                        add(f"{c}_rm_ell_{shape}_k{k:g}_r{r:g}",
                            ell(base, shape, k, risk_annual=r, name=f"{c} ell-{shape} kappa={k:g}, risk target {r:.0%}"))
    if "levtest" in groups:  # hypothesis check: Robust + explicit leverage limit (context RL)
        base = ctx["R"].with_(L_tar=1.6)
        add("RL_nomean", base.with_(name="RL no mean unc.", mean_unc=None))
        for m in [0.5, 1.0, 2.0, 4.0, 8.0]:
            add(f"RL_box_m{m:g}", base.with_(name=f"RL box rho x{m:g}", rho_mult=m))
        for k in [1.0, 4.0, 8.0, 16.0, 32.0]:
            add(f"RL_ell_I_k{k:g}", ell(base, "I", k, name=f"RL ell-I kappa={k:g}"))
    if "box" in groups:
        for c, base in ctx.items():
            for m in RHO_MULTS:
                add(f"{c}_box_m{m:g}", base.with_(name=f"{c} box rho x{m:g}", rho_mult=m))
    if "cov" in groups:
        for c, base in ctx.items():
            for unc in ["box", "ell"]:
                for v in VARRHOS:
                    add(f"{c}_cov{unc}_v{v:g}",
                        base.with_(name=f"{c} cov-{unc} varrho={v:g}", cov_unc=unc, varrho=v))
    if "stat" in groups:
        for c, base in ctx.items():
            for p in STAT_P:
                k = kappa_portfolio(p)
                add(f"{c}_stat_p{p:g}",
                    ell(base, "E", k, omega_normalise=False, name=f"{c} statistical ell p={p:g}"))
    if "full" in groups:  # both sets ellipsoidal
        for c, base in ctx.items():
            for shape in ["I", "D"]:
                for k in [2.0, 4.0, 8.0]:
                    for v in [0.08, 0.32]:
                        add(f"{c}_full_{shape}_k{k:g}_v{v:g}",
                            ell(base, shape, k, cov_unc="ell", varrho=v,
                                name=f"{c} ell-{shape} k={k:g} + cov-ell {v:g}"))
    return J


if __name__ == "__main__":
    from mkell.data import load

    dataset, signal = sys.argv[1], sys.argv[2]
    groups = sys.argv[3:] or ["paper", "kappa", "box", "cov", "stat", "full"]
    n = load(dataset).n_assets
    jobs = jobs_for(dataset, signal, groups, n)
    print(f"{len(jobs)} jobs", flush=True)
    df = run_jobs(jobs, processes=4)
    out = ROOT / "results" / "tables" / f"{dataset}_{signal}_metrics.csv"
    if out.exists():
        import pandas as pd

        old = pd.read_csv(out, index_col=0)
        df = pd.concat([old.drop(index=df.index, errors="ignore"), df])
    df.to_csv(out)
    print(df[["name", "Return", "Volatility", "Sharpe", "Turnover", "Leverage", "Drawdown"]].to_string())
