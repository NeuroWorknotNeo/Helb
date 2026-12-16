"""Picture of the uncertainty sets for n = 2 (for the speaker notes)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "presentation" / "notes" / "sets_2d.png"
t = np.linspace(0, 2 * np.pi, 400)
circle = np.stack([np.cos(t), np.sin(t)])
rho = 1.0


def ellipse(Omega, kappa):
    L = np.linalg.cholesky(Omega)
    return kappa * L @ circle


fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
box = np.array([[-1, 1, 1, -1, -1], [-1, -1, 1, 1, -1]]) * rho
cases = [
    ("Форма I: $\\Omega=\\rho^2 I$", np.eye(2) * rho**2,
     [(1.0, "κ = 1 (вписан)", "#257de0"), (np.sqrt(2), "κ = √2 (описан)", "#f47230")]),
    ("Форма D: $\\Omega\\propto\\mathrm{diag}(s_1^2,s_2^2)$, $s=(1,2)$", None, [(1.0, "κ = 1", "#257de0")]),
    ("Форма S: $\\Omega\\propto\\Sigma$, корреляция 0.8", None, [(1.0, "κ = 1", "#257de0")]),
]
S_D = np.diag([1.0, 4.0]); S_S = np.array([[1.0, 0.8 * 2], [0.8 * 2, 4.0]])
for ax, (title, Om, ks), S in zip(axes, cases, [None, S_D, S_S]):
    if Om is None:
        Om = rho**2 * S / (np.trace(S) / 2)  # normalisation used in the study
    ax.plot(*box, color="#191919", lw=2, ls="--", label="коробка |δᵢ| ≤ ρ")
    for k, lab, col in ks:
        ax.plot(*ellipse(Om, k), color=col, lw=2, label=f"эллипс, {lab}")
    ax.set_aspect("equal"); ax.set_xlim(-1.9, 1.9); ax.set_ylim(-1.9, 1.9)
    ax.axhline(0, color="#bbbbbb", lw=0.8); ax.axvline(0, color="#bbbbbb", lw=0.8)
    ax.set_xlabel("δ₁ (ошибка прогноза актива 1)"); ax.set_ylabel("δ₂")
    ax.set_title(title, fontsize=10, loc="left"); ax.legend(fontsize=8, loc="lower right")
fig.savefig(OUT, dpi=160)
