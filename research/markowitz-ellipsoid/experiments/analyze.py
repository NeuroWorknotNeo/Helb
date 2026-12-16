"""Tables and figures from the cached back-tests.

usage: python experiments/analyze.py <dataset> <signal>
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from runner import load_result, run_path  # noqa: E402

FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"

# validated default categorical palette (light mode), fixed order
C = {"I": "#257de0", "D": "#f47230", "S": "#00b894", "E": "#f2a600", "box": "#191919"}
MARK = {"I": "o", "D": "s", "S": "^", "E": "D", "box": "X"}
LABEL = {"I": "эллипс I (шар)", "D": "эллипс D (diag Σ)", "S": "эллипс S (Σ)",
         "E": "эллипс E (ошибки прогноза)", "box": "коробка (×ρ)"}
TEXT2 = "#666666"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": TEXT2, "axes.labelcolor": "#191919", "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "lines.linewidth": 2,
    "lines.markersize": 6, "legend.frameon": False, "figure.dpi": 110,
})

METRICS = [("Sharpe", "Шарп", 1, "{:.2f}"), ("Return", "Доходность, %", 100, "{:.1f}"),
           ("Volatility", "Волатильность, %", 100, "{:.1f}"), ("Turnover", "Оборот (год.)", 1, "{:.0f}"),
           ("MeanLeverage", "Средний левередж", 1, "{:.2f}"), ("Drawdown", "Макс. просадка, %", 100, "{:.1f}"),
           ("EffN", "N_eff = ‖w‖₁²/‖w‖₂²", 1, "{:.1f}"), ("Cash", "Средний вес кэша", 1, "{:.2f}")]

PAPER = {  # table 1 of the paper
    "Equal weight": (14.1, 20.1, 0.66, 1.2, 1.0, 50.5),
    "Basic Markowitz": (3.7, 14.5, 0.19, 1145.2, 9.3, 78.9),
    "Weight-limited": (20.2, 11.5, 1.69, 638.4, 5.1, 30.0),
    "Leverage-limited": (22.9, 11.9, 1.86, 383.6, 1.6, 14.9),
    "Turnover-limited": (19.0, 11.8, 1.54, 26.1, 6.5, 25.0),
    "Robust (box)": (15.7, 9.0, 1.64, 458.8, 3.2, 24.7),
    "Markowitz++": (38.6, 8.7, 4.32, 28.0, 1.8, 7.0),
}


def fmt_table(df: pd.DataFrame, cols=("Return", "Volatility", "Sharpe", "Turnover", "Leverage", "Drawdown", "EffN", "SolveMs")) -> str:
    f = {"Return": lambda x: f"{100*x:.1f}%", "Volatility": lambda x: f"{100*x:.1f}%",
         "Sharpe": lambda x: f"{x:.2f}", "Turnover": lambda x: f"{x:.1f}", "Leverage": lambda x: f"{x:.2f}",
         "MeanLeverage": lambda x: f"{x:.2f}", "Drawdown": lambda x: f"{100*x:.1f}%",
         "EffN": lambda x: f"{x:.1f}", "SolveMs": lambda x: "" if pd.isna(x) else f"{x:.1f}",
         "Cash": lambda x: f"{x:.2f}"}
    out = df[["name", *cols]].copy()
    for c in cols:
        out[c] = df[c].map(f[c])
    return out.set_index("name").to_markdown()


def paper_table(df: pd.DataFrame, dataset: str) -> str:
    keys = ["ew", "basic", "weight", "leverage", "turnover", "robust_box", "mpp_box"]
    sub = df.loc[[k for k in keys if k in df.index]]
    s = fmt_table(sub)
    if dataset == "sp100":
        p = pd.DataFrame(PAPER, index=["Return", "Volatility", "Sharpe", "Turnover", "Leverage", "Drawdown"]).T
        s += "\n\nДля сравнения — таблица 1 статьи (MOSEK):\n\n" + p.to_markdown()
    return s


def sweep_frame(df, ctx, shape):
    rows = df[df.index.str.startswith(f"{ctx}_ell_{shape}_k")].copy()
    rows["x"] = rows.index.str.replace(f"{ctx}_ell_{shape}_k", "").astype(float)
    return rows.sort_values("x")


def box_frame(df, ctx):
    rows = df[df.index.str.startswith(f"{ctx}_box_m")].copy()
    rows["x"] = rows.index.str.replace(f"{ctx}_box_m", "").astype(float)
    return rows.sort_values("x")


def plot_kappa(df, ctx, dataset, signal, n):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2), constrained_layout=True)
    for ax, (m, lab, sc, _) in zip(axes.flat, METRICS):
        for shape in ["I", "D", "S", "E"]:
            r = sweep_frame(df, ctx, shape)
            if len(r):
                ax.plot(r["x"], sc * r[m], color=C[shape], marker=MARK[shape], label=LABEL[shape])
        b = box_frame(df, ctx)
        if len(b):
            ax.plot(b["x"], sc * b[m], color=C["box"], marker=MARK["box"], ls="--", label=LABEL["box"])
        base = df.loc[f"{'robust_nomean' if ctx == 'R' else 'mpp_nomean'}", m] if (
            ("robust_nomean" if ctx == "R" else "mpp_nomean") in df.index) else None
        if base is not None:
            ax.axhline(sc * base, color=TEXT2, lw=1, ls=":", label="без неопр. среднего")
        for k, txt in [(1, "впис."), (np.sqrt(n), "√n")]:
            ax.axvline(k, color="#bbbbbb", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_title(lab, fontsize=10, loc="left")
        ax.set_xlabel("κ (эллипс) или множитель ρ (коробка)")
    axes.flat[0].legend(fontsize=8, loc="best")
    title = {"R": "Robust (базовый Марковиц + неопр. μ и Σ)", "M": "Markowitz++"}[ctx]
    fig.suptitle(f"{dataset}, сигнал {signal}: чувствительность к κ и форме Ω — {title}. "
                 f"Вертикали: κ=1 (вписанный шар), κ=√n (описанный)", fontsize=11)
    fig.savefig(FIG / f"{dataset}_{signal}_kappa_{ctx}.png", dpi=130)
    plt.close(fig)


def plot_cov(df, dataset, signal):
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), constrained_layout=True)
    for row, ctx in enumerate(["R", "M"]):
        for ax, (m, lab, sc, _) in zip(axes[row], [METRICS[0], METRICS[2], METRICS[3], METRICS[6]]):
            for unc, col, mk in [("box", C["box"], MARK["box"]), ("ell", C["I"], MARK["I"])]:
                r = df[df.index.str.startswith(f"{ctx}_cov{unc}_v")].copy()
                if not len(r):
                    continue
                r["x"] = r.index.str.replace(f"{ctx}_cov{unc}_v", "").astype(float)
                r = r.sort_values("x")
                ax.plot(r["x"], sc * r[m], color=col, marker=mk,
                        label={"box": "коробка |Δij| ≤ ϱ sᵢsⱼ", "ell": "эллипс ‖D⁻¹ΔD⁻¹‖_F ≤ ϱ"}[unc])
            ax.set_xscale("log")
            ax.set_xlabel("ϱ")
            ax.set_title(f"{'Robust' if ctx == 'R' else 'Markowitz++'}: {lab}", fontsize=10, loc="left")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"{dataset}, сигнал {signal}: неопределённость ковариации — коробка vs эллипсоид", fontsize=11)
    fig.savefig(FIG / f"{dataset}_{signal}_cov.png", dpi=130)
    plt.close(fig)


def yearly(dataset, signal, keys: dict[str, str]):
    rows = []
    for key, label in keys.items():
        if not run_path(dataset, signal, key).exists():
            continue
        res = load_result(dataset, signal, key)
        for y in sorted(set(res.history.year)):
            mask = res.history.year == y
            if mask.sum() < 50:
                continue
            sub = res.subset(mask)
            rows.append(dict(strategy=label, year=y, Return=sub.mean_return, Volatility=sub.volatility,
                             Sharpe=sub.sharpe))
    return pd.DataFrame(rows)


def plot_yearly(yd: pd.DataFrame, dataset, signal):
    cols = ["#191919", C["I"], C["D"], C["S"]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), constrained_layout=True)
    for ax, (m, lab, sc) in zip(axes, [("Return", "Доходность, %", 100), ("Volatility", "Волатильность, %", 100),
                                      ("Sharpe", "Шарп", 1)]):
        for (name, g), col, mk in zip(yd.groupby("strategy", sort=False), cols, ["X", "o", "s", "^"]):
            ax.plot(g["year"], sc * g[m], color=col, marker=mk, label=name)
        ax.set_title(lab, loc="left", fontsize=10)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{dataset}, сигнал {signal}: годовые метрики", fontsize=11)
    fig.savefig(FIG / f"{dataset}_{signal}_yearly.png", dpi=130)
    plt.close(fig)


def best_per_family(df, ctx):
    out = []
    for fam, pat in [("коробка", f"{ctx}_box_m")] + [(f"эллипс {s}", f"{ctx}_ell_{s}_k") for s in "IDSE"]:
        r = df[df.index.str.startswith(pat)]
        if len(r):
            k = r["Sharpe"].idxmax()
            out.append(dict(family=fam, key=k, **r.loc[k, ["Sharpe", "Return", "Volatility", "Turnover",
                                                           "MeanLeverage", "Drawdown", "EffN"]].to_dict()))
    return pd.DataFrame(out)


def daily_excess(dataset, signal, key) -> pd.Series:
    res = load_result(dataset, signal, key)
    r = res.portfolio_returns
    return r - res.rf.loc[r.index]


def walk_forward(dataset, signal, families: dict[str, list[str]], train_years: int = 2,
                 vol_floor: float = 0.05):
    """Each year pick the member of a family with the best Sharpe over the previous
    ``train_years`` years and use its (cached) daily returns in that year.

    Approximation: switching between configurations at the turn of the year is free
    (the cached runs are independent back-tests)."""
    cache = {}
    out = {}
    for fam, keys in families.items():
        keys = [k for k in keys if run_path(dataset, signal, k).exists()]
        if not keys:
            continue
        for k in keys:
            if k not in cache:
                res = load_result(dataset, signal, k)
                cache[k] = (daily_excess(dataset, signal, k), res.daily_turnover)
        years = sorted(set(cache[keys[0]][0].index.year))
        parts, turn, picks = [], [], []
        for y in years[train_years:]:
            def window(k):
                x = cache[k][0]
                return x[(x.index.year >= y - train_years) & (x.index.year < y)]

            def sr(k):
                x = window(k)
                return x.mean() / x.std()

            # as in the paper's tuning, candidates must satisfy a risk requirement: here the
            # in-sample volatility must be at least ``vol_floor`` (otherwise near-cash portfolios
            # with tiny, noisy returns win on Sharpe)
            ok = [k for k in keys if window(k).std() * np.sqrt(252) >= vol_floor] or keys
            best = max(ok, key=sr)
            picks.append(best)
            x, t = cache[best]
            parts.append(x[x.index.year == y])
            turn.append(t[t.index.year == y])
        r = pd.concat(parts)
        tt = pd.concat(turn)
        ppy = 252
        v = (1 + r).cumprod()
        out[fam] = dict(Sharpe=r.mean() / r.std() * np.sqrt(ppy), ExcessReturn=r.mean() * ppy,
                        Volatility=r.std() * np.sqrt(ppy), Turnover=tt.mean() * ppy,
                        Drawdown=-(v / v.cummax() - 1).min(),
                        picks=" ".join(pd.Series(picks).value_counts().head(3).index), series=r)
    return out


def sharpe_diff_bootstrap(a: pd.Series, b: pd.Series, block: int = 21, B: int = 2000, seed: int = 0):
    """Moving-block bootstrap of Sharpe(a) - Sharpe(b) (paired daily excess returns)."""
    idx = a.index.intersection(b.index)
    x, y = a.loc[idx].values, b.loc[idx].values
    T = len(x)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    d0 = (x.mean() / x.std() - y.mean() / y.std()) * np.sqrt(252)
    ds = np.empty(B)
    for i in range(B):
        st = rng.integers(0, T - block, size=nb)
        ii = (st[:, None] + np.arange(block)[None, :]).ravel()[:T]
        xs, ys = x[ii], y[ii]
        ds[i] = (xs.mean() / xs.std() - ys.mean() / ys.std()) * np.sqrt(252)
    lo, hi = np.quantile(ds, [0.025, 0.975])
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return d0, lo, hi, p


def families_for(df, ctx):
    fam = {"коробка (ρ×m)": [k for k in df.index if k.startswith(f"{ctx}_box_m")]}
    for sh in "IDSE":
        fam[f"эллипс {sh} (κ)"] = [k for k in df.index if k.startswith(f"{ctx}_ell_{sh}_k")]
    fam["эллипс, любая форма"] = [k for k in df.index if k.startswith(f"{ctx}_ell_")]
    fam["без неопр. среднего"] = [{"R": "robust_nomean", "M": "mpp_nomean"}.get(ctx, f"{ctx}_nomean")] + [f"{ctx}_nomean"]
    return {k: v for k, v in fam.items() if v}


def main(dataset, signal):
    df = pd.read_csv(TAB / f"{dataset}_{signal}_metrics.csv", index_col=0)
    from mkell.data import load

    n = load(dataset).n_assets
    md = [f"# {dataset}, сигнал {signal}\n", "## Аналог таблицы 1\n", paper_table(df, dataset), ""]
    for ctx in ["R", "M"]:
        if df.index.str.startswith(f"{ctx}_ell").any():
            plot_kappa(df, ctx, dataset, signal, n)
            md += [f"## Контекст {ctx}: лучшие (по Шарпу, in-sample!) в каждом семействе\n",
                   best_per_family(df, ctx).round(3).to_markdown(index=False), ""]
            sel = [k for k in df.index if k.startswith(f"{ctx}_")]
            md += [f"## Контекст {ctx}: все прогоны\n", fmt_table(df.loc[sel], cols=(
                "Return", "Volatility", "Sharpe", "Turnover", "MeanLeverage", "Drawdown", "EffN", "Cash", "SolveMs")), ""]
    for ctx in ["R", "M"]:
        sel = [k for k in df.index if k.startswith(f"{ctx}_rm_")]
        if sel:
            md += [f"## Контекст {ctx}: сравнение при выровненном риске (другой целевой риск)\n",
                   fmt_table(df.loc[sel], cols=("Return", "Volatility", "Sharpe", "Turnover", "MeanLeverage",
                                                "Drawdown", "EffN")), ""]
    # walk-forward selection of the radius and pairwise Sharpe tests
    for ctx in ["R", "M"]:
        fams = families_for(df, ctx)
        if len(fams) < 2:
            continue
        wf = walk_forward(dataset, signal, fams)
        tab = pd.DataFrame({k: {m: v[m] for m in ["Sharpe", "ExcessReturn", "Volatility", "Turnover", "Drawdown",
                                                   "picks"]} for k, v in wf.items()}).T
        md += [f"## Контекст {ctx}: walk-forward выбор радиуса (по Шарпу за 2 предыдущих года среди кандидатов с волатильностью ≥ 5%)\n",
               tab.to_markdown(floatfmt=".3f"), ""]
        if "коробка (ρ×m)" in wf:
            rows = []
            for k, v in wf.items():
                if k == "коробка (ρ×m)":
                    continue
                d, lo, hi, p = sharpe_diff_bootstrap(v["series"], wf["коробка (ρ×m)"]["series"])
                rows.append(dict(vs_box=k, dSharpe=d, ci_lo=lo, ci_hi=hi, p=p))
            md += [f"Разница Шарпа (walk-forward) с коробкой, блочный бутстрап (блок 21 день, 95% ДИ):\n",
                   pd.DataFrame(rows).to_markdown(index=False, floatfmt=".3f"), ""]
    if df.index.str.contains("_cov").any():
        plot_cov(df, dataset, signal)
    yd = yearly(dataset, signal, {"mpp_box": "Markowitz++ (коробка)", "M_ell_I_k4": "M++ эллипс I, κ=4",
                                  "M_ell_D_k4": "M++ эллипс D, κ=4", "M_ell_S_k4": "M++ эллипс S, κ=4"})
    if len(yd):
        plot_yearly(yd, dataset, signal)
        yd.to_csv(TAB / f"{dataset}_{signal}_yearly.csv", index=False)
    (TAB / f"{dataset}_{signal}_report.md").write_text("\n".join(md))
    print("\n".join(md[:6]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
