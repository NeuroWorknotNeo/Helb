"""Uncertainty sets for the mean and the covariance: box (paper) and ellipsoid (this study).

Mean (return forecast) uncertainty, mu_true = mu + delta:

  box        U = { delta : |delta_i| <= rho_i }                 R_wc = mu^T w - rho^T |w|
  ellipsoid  U = { delta : delta^T Omega^{-1} delta <= kappa^2 } R_wc = mu^T w - kappa ||Omega^{1/2} w||_2

Covariance uncertainty, Sigma_true = Sigma + Delta, D = diag(s), s_i = Sigma_ii^{1/2}:

  box        |Delta_ij| <= varrho s_i s_j        sigma_wc^2 = sigma^2 + varrho (s^T |w|)^2
  ellipsoid  ||D^{-1} Delta D^{-1}||_F <= varrho  sigma_wc^2 = sigma^2 + varrho ||s o w||_2^2

Shapes of Omega.  To make kappa comparable across shapes we normalise every
shape matrix S to unit average diagonal and scale it with the same scalar rho
that the paper uses for the box (20% quantile of |mu|):

  Omega = rho^2 * S / (tr(S) / n)

so that kappa = 1, S = I is the ball of radius rho inscribed in the paper's box,
and kappa = sqrt(n) is the ball circumscribing it.
"""

from __future__ import annotations

import numpy as np
from scipy import special, stats

SHAPES = {
    "I": "identity (ball)",
    "D": "diag(Sigma): volatility-scaled axes",
    "S": "Sigma: full return covariance",
    "E": "covariance of past forecast errors (EWMA, shrunk to diagonal)",
}


def shape_matrix(shape: str, cov: np.ndarray, err_cov: np.ndarray | None) -> np.ndarray:
    n = cov.shape[0]
    if shape == "I":
        return np.eye(n)
    if shape == "D":
        return np.diag(np.diag(cov))
    if shape == "S":
        return cov
    if shape == "E":
        if err_cov is None:
            raise ValueError("shape 'E' needs error covariances")
        return err_cov
    raise ValueError(shape)


def omega_factor(shape: str, rho: float, cov: np.ndarray, err_cov: np.ndarray | None,
                 normalise: bool = True) -> np.ndarray:
    """Return A with A^T A = Omega, so that ||Omega^{1/2} w||_2 = ||A w||_2."""
    S = shape_matrix(shape, cov, err_cov)
    n = S.shape[0]
    if normalise and rho == 0.0:
        # all forecasts are zero (e.g. a real signal before it is calibrated): no uncertainty penalty
        return np.zeros((n, n))
    if normalise:
        S = S * (rho**2 / (np.trace(S) / n))
    if shape in ("I", "D"):
        return np.diag(np.sqrt(np.diag(S)))
    # robust Cholesky (tiny ridge for shrunk error covariances)
    eps = 1e-12 * max(np.trace(S) / n, 1e-300)
    L = np.linalg.cholesky(S + eps * np.eye(n))
    return L.T


# ----------------------------------------------------------------------------
# Calibrations of kappa (see theory.md, section 4)
# ----------------------------------------------------------------------------


def kappa_inscribed() -> float:
    """Diagonal ellipsoid touching the faces of the box (Omega = diag(rho^2))."""
    return 1.0


def kappa_circumscribed(n: int) -> float:
    """Diagonal ellipsoid through the vertices of the box."""
    return float(np.sqrt(n))


def kappa_equal_volume(n: int) -> float:
    """Diagonal ellipsoid with the same volume as the box: kappa^n V_n = 2^n."""
    log_vn = (n / 2) * np.log(np.pi) - special.gammaln(n / 2 + 1)
    return float(np.exp(np.log(2.0) - log_vn / n))


def kappa_chi2(n: int, p: float) -> float:
    """Joint confidence level p for Gaussian errors: kappa^2 = chi2_n quantile."""
    return float(np.sqrt(stats.chi2.ppf(p, n)))


def kappa_portfolio(p: float) -> float:
    """Per-portfolio confidence level p: P(delta^T w >= -kappa ||Omega^{1/2} w||) = p."""
    return float(stats.norm.ppf(p))


def box_joint_level(n: int, z: float) -> float:
    """Joint Gaussian coverage of the box |delta_i| <= z omega_i (independent errors)."""
    return float((2 * stats.norm.cdf(z) - 1) ** n)
