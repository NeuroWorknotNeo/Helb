"""Trading policies: the Markowitz problem (19) of Boyd et al. and its softened
version (Markowitz++), with a choice of the uncertainty set for the mean
(box / ellipsoid) and for the covariance (box / ellipsoid).

The problems are written once as parametrised (DPP) CVXPY problems and then
re-solved every day with new parameter values, as in experiments/scaling_small.py
of the reference code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import cvxpy as cp
import numpy as np

from .uncertainty import omega_factor

BIG = None  # "no limit"


@dataclass(frozen=True)
class Spec:
    name: str
    # mean uncertainty
    mean_unc: str | None = None  # None | "box" | "ell"
    rho_quantile: float = 0.2  # rho = quantile of |mu| (paper: 20th percentile)
    rho_mult: float = 1.0  # extra multiplier (sensitivity analysis of the box)
    shape: str = "I"  # Omega shape for "ell" (see uncertainty.SHAPES)
    kappa: float = 1.0  # radius of the ellipsoid
    omega_normalise: bool = True  # False: Omega = raw error covariance ("statistical" ellipsoid)
    # covariance uncertainty
    cov_unc: str | None = None  # None | "box" | "ell"
    varrho: float = 0.02
    # hard limits (None = absent)
    w_min: float | None = None
    w_max: float | None = None
    c_min: float | None = None
    c_max: float | None = None
    z_max: float | None = None
    L_tar: float | None = None
    T_tar: float | None = None  # daily turnover
    # costs and soft constraints (Markowitz++)
    costs: bool = False
    gamma_hold: float = 1.0
    gamma_trade: float = 1.0
    soft: bool = False  # soften risk, leverage and turnover
    gamma_risk: float = 5e-2
    gamma_lev: float = 5e-4
    gamma_turn: float = 5e-3  # the reference code (tuning_soft.py) uses 5e-3; the paper text says 2.5e-3
    risk_annual: float = 0.10
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    def with_(self, **kw) -> "Spec":
        return replace(self, **kw)


class Policy:
    """A compiled policy; call it with the day's data to get (w, c, info)."""

    def __init__(self, spec: Spec, n: int, periods_per_year: float = 252.0):
        self.spec = s = spec
        self.n = n
        self.sigma_tar = s.risk_annual / np.sqrt(periods_per_year)

        w, c = cp.Variable(n), cp.Variable()
        self.w, self.c = w, c
        P = {}
        P["mu"] = cp.Parameter(n)
        P["w_prev"] = cp.Parameter(n)
        P["chol"] = cp.Parameter((n, n))
        P["rf"] = cp.Parameter()

        z = cp.Variable(n)  # trades; an explicit variable keeps the problem DPP
        T = cp.norm1(z) / 2
        L = cp.norm1(w)
        abs_w = cp.abs(w)

        ret = P["mu"] @ w + P["rf"] * c
        if s.mean_unc == "box":
            P["rho"] = cp.Parameter(n, nonneg=True)
            ret_wc = ret - P["rho"] @ abs_w
        elif s.mean_unc == "ell":
            if s.shape in ("I", "D"):
                P["a"] = cp.Parameter(n, nonneg=True)  # diagonal factor
                ret_wc = ret - cp.norm2(cp.multiply(P["a"], w))
            else:
                P["A"] = cp.Parameter((n, n))
                ret_wc = ret - cp.norm2(P["A"] @ w)
        else:
            ret_wc = ret

        risk = cp.norm2(P["chol"].T @ w)
        if s.cov_unc is not None:
            P["volas"] = cp.Parameter(n, nonneg=True)
            if s.cov_unc == "box":
                unc = np.sqrt(s.varrho) * (P["volas"] @ abs_w)
            elif s.cov_unc == "ell":
                unc = np.sqrt(s.varrho) * cp.norm2(cp.multiply(P["volas"], w))
            else:
                raise ValueError(s.cov_unc)
            risk_wc = cp.norm2(cp.hstack([risk, unc]))
        else:
            risk_wc = risk

        obj = ret_wc
        if s.costs:
            P["k_short"] = cp.Parameter(n, nonneg=True)
            P["k_borrow"] = cp.Parameter(nonneg=True)
            P["k_spread"] = cp.Parameter(n, nonneg=True)
            hold = P["k_short"] @ cp.pos(-w) + P["k_borrow"] * cp.pos(-c)
            trade = P["k_spread"] @ cp.abs(z)
            obj = obj - s.gamma_hold * hold - s.gamma_trade * trade

        cons = [cp.sum(w) + c == 1, z == w - P["w_prev"]]
        if s.w_min is not None:
            cons.append(w >= s.w_min)
        if s.w_max is not None:
            cons.append(w <= s.w_max)
        if s.c_min is not None:
            cons.append(c >= s.c_min)
        if s.c_max is not None:
            cons.append(c <= s.c_max)
        if s.z_max is not None:
            cons += [z <= s.z_max, z >= -s.z_max]

        if s.soft:
            obj = obj - s.gamma_risk * cp.pos(risk_wc - self.sigma_tar)
            if s.L_tar is not None:
                obj = obj - s.gamma_lev * cp.pos(L - s.L_tar)
            if s.T_tar is not None:
                obj = obj - s.gamma_turn * cp.pos(T - s.T_tar)
        else:
            cons.append(risk_wc <= self.sigma_tar)
            if s.L_tar is not None:
                cons.append(L <= s.L_tar)
            if s.T_tar is not None:
                cons.append(T <= s.T_tar)

        self.params = P
        self.problem = cp.Problem(cp.Maximize(obj), cons)
        assert self.problem.is_dpp()
        self.risk_wc, self.ret_wc, self.ret = risk_wc, ret_wc, ret

    def set_values(self, mu, w_prev, chol, cov, rf, err_cov=None, spread=None, risk_free=None):
        s, P = self.spec, self.params
        P["mu"].value = mu
        P["w_prev"].value = w_prev
        P["chol"].value = chol
        P["rf"].value = rf
        volas = np.sqrt(np.diag(cov))
        rho = s.rho_mult * np.quantile(np.abs(mu), s.rho_quantile)
        if "rho" in P:
            P["rho"].value = rho * np.ones(self.n)
        if "a" in P or "A" in P:
            A = s.kappa * omega_factor(s.shape, rho, cov, err_cov, normalise=s.omega_normalise)
            if "a" in P:
                P["a"].value = np.diag(A).copy()
            else:
                P["A"].value = A
        if "volas" in P:
            P["volas"].value = volas
        if s.costs:
            P["k_short"].value = 3e-4 * np.ones(self.n)  # 7.5% annualised
            P["k_borrow"].value = max(rf, 0.0)
            P["k_spread"].value = spread / 2

    def solve(self, solver: str = cp.CLARABEL):
        try:
            self.problem.solve(solver=solver)
            ok = self.problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
        except cp.SolverError:
            ok = False
        return ok


def paper_specs(risk_annual: float = 0.10) -> dict[str, Spec]:
    """The policies of table 1 in Boyd et al. (except tuned Markowitz++)."""
    base = Spec("Basic Markowitz", risk_annual=risk_annual)
    mpp = Spec(
        "Markowitz++",
        mean_unc="box",
        cov_unc="box",
        varrho=0.02,
        w_min=-0.05,
        w_max=0.10,
        c_min=-0.05,
        c_max=1.0,
        z_max=0.10,
        L_tar=1.6,
        T_tar=25 / 252,
        costs=True,
        soft=True,
        risk_annual=risk_annual,
    )
    return {
        "basic": base,
        "weight": base.with_(name="Weight-limited", w_min=-0.05, w_max=0.10, c_min=-0.05, c_max=1.0),
        "leverage": base.with_(name="Leverage-limited", L_tar=1.6),
        "turnover": base.with_(name="Turnover-limited", T_tar=50 / 252 / 2),
        "robust_box": base.with_(name="Robust (box)", mean_unc="box", cov_unc="box", varrho=0.02),
        "mpp_box": mpp,
    }
