"""Robustness of the walk-forward comparison to the volatility floor, and the
leverage / N_eff of the selected configurations.  Writes results/tables/robustness.md"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))
from analyze import TAB, families_for, walk_forward  # noqa: E402

SETS = [("sp100", "synthetic", "S&P100 IC .15"), ("sp100", "synthetic0.1", "S&P100 IC .10"),
        ("sp100", "synthetic0.05", "S&P100 IC .05"), ("sp100", "momentum", "S&P100 mom."),
        ("ftse100", "synthetic", "FTSE IC .15"), ("ftse100", "momentum", "FTSE mom.")]
FAMS = ["коробка (ρ×m)", "эллипс I (κ)", "эллипс D (κ)"]
out = ["# Устойчивость сравнения к порогу волатильности при walk-forward выборе\n",
       "Шарп out-of-sample (коробка / эллипс I / эллипс D) при разных порогах in-sample волатильности.\n"]
for ctx in ["R", "M"]:
    rows = []
    for d, s, name in SETS:
        df = pd.read_csv(TAB / f"{d}_{s}_metrics.csv", index_col=0)
        fams = {k: v for k, v in families_for(df, ctx).items() if k in FAMS}
        row = {"данные": name}
        for floor in [0.0, 0.03, 0.05, 0.07]:
            wf = walk_forward(d, s, fams, vol_floor=floor)
            row[f"порог {floor:.0%}"] = " / ".join(f"{wf[k]['Sharpe']:.2f}" for k in FAMS)
        rows.append(row)
    out += [f"## Контекст {ctx}\n", pd.DataFrame(rows).to_markdown(index=False), ""]
# leverage and N_eff of every configuration (full sample) for the weak-signal sets, context R
rows = []
for d, s, name in SETS:
    df = pd.read_csv(TAB / f"{d}_{s}_metrics.csv", index_col=0)
    for fam, pat in [("коробка", "R_box_m"), ("эллипс I", "R_ell_I_k"), ("эллипс D", "R_ell_D_k")]:
        r = df[df.index.str.startswith(pat)]
        best = r["Sharpe"].idxmax()
        rows.append(dict(данные=name, семейство=fam, лучший=best, Sharpe=r.loc[best, "Sharpe"],
                         MeanLeverage=r.loc[best, "MeanLeverage"], EffN=r.loc[best, "EffN"],
                         Turnover=r.loc[best, "Turnover"]))
out += ["## Контекст R: лучшая (in-sample) конфигурация каждого семейства\n",
        pd.DataFrame(rows).round(2).to_markdown(index=False), ""]
(TAB / "robustness.md").write_text("\n".join(out))
print("\n".join(out))
