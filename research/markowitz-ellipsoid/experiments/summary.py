"""Cross-data-set summary: walk-forward Sharpe of each family and its difference to the box.

usage: python experiments/summary.py   (writes results/tables/summary.md)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from analyze import TAB, families_for, sharpe_diff_bootstrap, walk_forward  # noqa: E402

RUNS = [("sp100", "synthetic", "S&P100, синт. IC 0.15 (статья)"),
        ("sp100", "synthetic0.1", "S&P100, синт. IC 0.10"),
        ("sp100", "synthetic0.05", "S&P100, синт. IC 0.05"),
        ("sp100", "momentum", "S&P100, моментум+реверс"),
        ("ftse100", "synthetic", "FTSE100, синт. IC 0.15"),
        ("ftse100", "momentum", "FTSE100, моментум+реверс"),
        ("nasdaq200", "synthetic", "NASDAQ-200, синт. IC 0.15")]
FAMS = ["коробка (ρ×m)", "эллипс I (κ)", "эллипс D (κ)", "эллипс S (κ)", "эллипс E (κ)"]


def main():
    out = ["# Сводка: walk-forward выбор радиуса, все наборы данных\n",
           "Каждый год радиус (κ или множитель ρ) выбирается по Шарпу за два предыдущих года среди "
           "кандидатов с волатильностью ≥ 5%; в ячейке — Шарп out-of-sample, в скобках — разница с "
           "коробкой и 95% ДИ блочного бутстрапа. Жирным — ДИ не содержит 0.\n"]
    for ctx, title in [("R", "Robust (базовый Марковиц + неопределённость μ и Σ)"), ("M", "Markowitz++")]:
        rows = []
        for d, s, name in RUNS:
            f = TAB / f"{d}_{s}_metrics.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f, index_col=0)
            fams = {k: v for k, v in families_for(df, ctx).items() if k in FAMS}
            wf = walk_forward(d, s, fams)
            row = {"данные": name}
            box = wf.get("коробка (ρ×m)")
            for k in FAMS:
                if k not in wf:
                    row[k] = ""
                    continue
                if k == "коробка (ρ×m)" or box is None:
                    row[k] = f"{wf[k]['Sharpe']:.2f}"
                    continue
                dd, lo, hi, p = sharpe_diff_bootstrap(wf[k]["series"], box["series"])
                cell = f"{wf[k]['Sharpe']:.2f} ({dd:+.2f} [{lo:+.2f}, {hi:+.2f}])"
                row[k] = f"**{cell}**" if (lo > 0 or hi < 0) else cell
            rows.append(row)
            print(ctx, name, flush=True)
        out += [f"## {title}\n", pd.DataFrame(rows).to_markdown(index=False), ""]

    sc = pd.read_csv(TAB / "scaling.csv")
    piv = sc.pivot_table(index=["n", "k"], columns=["mean_unc", "cov_unc"], values="solve_s")
    piv.columns = [f"μ:{a} / Σ:{b}" for a, b in piv.columns]
    out += ["## Время решения Markowitz++ (Clarabel, с, среднее по 3 случайным задачам)\n",
            piv.round(3).to_markdown(), ""]
    (TAB / "summary.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
