"""Compact figures for the slides."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from analyze import C, MARK, TAB, FIG, box_frame, sweep_frame, families_for, walk_forward, sharpe_diff_bootstrap  # noqa

LAB = {"I": "эллипс I", "D": "эллипс D", "S": "эллипс S", "box": "коробка (κ = множитель ρ)"}


def kappa_compact():
    df = pd.read_csv(TAB / "sp100_synthetic_metrics.csv", index_col=0)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), constrained_layout=True)
    for row, ctx in enumerate(["R", "M"]):
        for ax, (m, lab, sc) in zip(axes[row], [("Sharpe", "Шарп", 1), ("MeanLeverage", "Средний левередж", 1),
                                                ("EffN", "N_eff", 1)]):
            for sh in ["I", "D", "S"]:
                r = sweep_frame(df, ctx, sh)
                r = r[r["x"] <= 32]
                ax.plot(r["x"], sc * r[m], color=C[sh], marker=MARK[sh], label=LAB[sh])
            b = box_frame(df, ctx)
            ax.plot(b["x"], sc * b[m], color=C["box"], marker=MARK["box"], ls="--", label=LAB["box"])
            ax.set_xscale("log", base=2)
            ax.set_title(f"{'Robust' if ctx == 'R' else 'Markowitz++'}: {lab}", loc="left", fontsize=11)
            ax.set_xlabel("κ")
    axes[0, 0].legend(fontsize=9)
    fig.savefig(FIG / "slide_kappa.png", dpi=170)


def forest():
    sets = [("sp100", "synthetic", "S&P100, IC 0.15"), ("sp100", "synthetic0.1", "S&P100, IC 0.10"),
            ("sp100", "synthetic0.05", "S&P100, IC 0.05"), ("sp100", "momentum", "S&P100, моментум"),
            ("ftse100", "synthetic", "FTSE100, IC 0.15"), ("ftse100", "momentum", "FTSE100, моментум"),
            ("nasdaq200", "synthetic", "NASDAQ-200, IC 0.15")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0), layout="constrained", sharey=True)
    rows = []
    for ax, ctx in zip(axes, ["R", "M"]):
        for i, (d, s, name) in enumerate(sets):
            df = pd.read_csv(TAB / f"{d}_{s}_metrics.csv", index_col=0)
            f = families_for(df, ctx)
            fams = {k: f[k] for k in ["коробка (ρ×m)", "эллипс I (κ)", "эллипс S (κ)"]}
            wf = walk_forward(d, s, fams)
            for j, (k, sh) in enumerate([("эллипс I (κ)", "I"), ("эллипс S (κ)", "S")]):
                dd, lo, hi, p = sharpe_diff_bootstrap(wf[k]["series"], wf["коробка (ρ×m)"]["series"])
                y = i + (j - 0.5) * 0.3
                ax.plot([lo, hi], [y, y], color=C[sh], lw=2)
                ax.plot(dd, y, MARK[sh], color=C[sh], ms=8, label=LAB[sh] if i == 0 else None)
                rows.append(dict(ctx=ctx, data=name, shape=sh, d=dd, lo=lo, hi=hi))
        ax.axvline(0, color="#666666", lw=1)
        ax.set_yticks(range(len(sets)), [n for *_, n in sets])
        ax.set_xlabel("Шарп(эллипс) − Шарп(коробка), 95% ДИ")
        ax.set_title("Robust" if ctx == "R" else "Markowitz++", loc="left", fontsize=11)
    axes[0].invert_yaxis()  # shared y axis: invert once
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2, fontsize=10)
    fig.savefig(FIG / "slide_forest.png", dpi=170)
    pd.DataFrame(rows).to_csv(TAB / "forest.csv", index=False)


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] == "kappa":
        kappa_compact()
    if len(sys.argv) < 2 or sys.argv[1] == "forest":
        forest()
