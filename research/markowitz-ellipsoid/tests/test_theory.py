"""Numerical checks of the statements in theory.md.  Run: python -m pytest tests -q"""

import cvxpy as cp
import numpy as np

rng = np.random.default_rng(0)
n = 12
A = rng.normal(size=(n, n))
Sigma = A @ A.T / n + 0.1 * np.eye(n)
s = np.sqrt(np.diag(Sigma))
mu = rng.normal(scale=0.1, size=n)
B = rng.normal(size=(n, n))
Omega = B @ B.T / n + 0.05 * np.eye(n)
Oh = np.linalg.cholesky(Omega).T  # Oh^T Oh = Omega


def test_theorem1_worst_case_return():
    w = rng.normal(size=n)
    kappa = 1.7
    d = cp.Variable(n)
    p = cp.Problem(cp.Minimize((mu + d) @ w), [cp.quad_form(d, np.linalg.inv(Omega)) <= kappa**2])
    p.solve()
    assert np.isclose(p.value, mu @ w - kappa * np.linalg.norm(Oh @ w), rtol=1e-5)


def test_theorem2_frobenius_worst_case_risk():
    w = rng.normal(size=n)
    varrho = 0.3
    E = cp.Variable((n, n), symmetric=True)
    D = np.diag(s)
    p = cp.Problem(cp.Maximize(w @ (Sigma + D @ E @ D) @ w), [cp.norm(E, "fro") <= varrho])
    p.solve()
    assert np.isclose(p.value, w @ Sigma @ w + varrho * np.sum((s * w) ** 2), rtol=1e-5)


def test_box_covariance_worst_case_risk():
    w = rng.normal(size=n)
    varrho = 0.3
    E = cp.Variable((n, n), symmetric=True)
    D = np.diag(s)
    p = cp.Problem(cp.Maximize(w @ (Sigma + D @ E @ D) @ w), [cp.abs(E) <= varrho])
    p.solve()
    assert np.isclose(p.value, w @ Sigma @ w + varrho * (s @ np.abs(w)) ** 2, rtol=1e-5)


def robust(penalty, sigma_tar=0.5):
    w = cp.Variable(n)
    cons = [cp.norm2(np.linalg.cholesky(Sigma).T @ w) <= sigma_tar]
    p = cp.Problem(cp.Maximize(mu @ w - penalty(w)), cons)
    p.solve()
    return w.value, cons[0].dual_value


def test_prop3_ellipsoid_is_covariance_shrinkage():
    kappa, sigma_tar = 0.4, 0.5
    w, nu = robust(lambda w: kappa * cp.norm2(Oh @ w), sigma_tar)
    a = kappa / np.linalg.norm(Oh @ w)
    tau = a * sigma_tar / nu
    w_shrunk = np.linalg.solve(Sigma + tau * Omega, mu)
    w_shrunk *= sigma_tar / np.sqrt(w_shrunk @ Sigma @ w_shrunk)
    assert np.allclose(w, w_shrunk, atol=1e-4)


def test_prop3_omega_sigma_keeps_direction():
    kappa = 0.2
    w, _ = robust(lambda w: kappa * cp.norm2(np.linalg.cholesky(Sigma).T @ w))
    w0 = np.linalg.solve(Sigma, mu)
    w0 *= 0.5 / np.sqrt(w0 @ Sigma @ w0)
    assert np.allclose(w, w0, atol=1e-4)
    # above the threshold kappa > SR* everything goes to cash
    sr = np.sqrt(mu @ np.linalg.solve(Sigma, mu))
    w, _ = robust(lambda w: 1.01 * sr * cp.norm2(np.linalg.cholesky(Sigma).T @ w))
    assert np.allclose(w, 0, atol=1e-5)


def test_prop5_zero_portfolio_threshold():
    k_star = np.sqrt(mu @ np.linalg.solve(Omega, mu))
    w, _ = robust(lambda w: 0.99 * k_star * cp.norm2(Oh @ w))
    assert np.linalg.norm(w) > 1e-3
    w, _ = robust(lambda w: 1.01 * k_star * cp.norm2(Oh @ w))
    assert np.linalg.norm(w) < 1e-5


def test_prop4_box_is_sparse_ellipse_is_not():
    rho = np.quantile(np.abs(mu), 0.5)
    wb, _ = robust(lambda w: rho * cp.norm1(w))
    we, _ = robust(lambda w: 2.0 * rho * cp.norm2(w))
    assert np.sum(np.abs(wb) < 1e-6) >= 1
    assert np.sum(np.abs(we) < 1e-6) == 0
