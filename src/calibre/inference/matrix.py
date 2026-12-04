"""Daily "matrix pricing" baseline: a robust, temporally-regularised cross-section.

Desk practice prices an untraded bond off a rating x sector x tenor grid of
comparable spreads. We estimate that grid as a linear model refitted every day
on a recency-weighted trailing window of clean prints:

    s = theta . m(x)          m(x) = [1, notch one-hot, sector one-hot,
                                       seniority one-hot, ln(1+T), ln(1+T)*notch_c,
                                       ln(size), sector one-hot * notch_c]

solved by iteratively-reweighted least squares with a Huber loss and the
penalty

    lam_prior * ||theta - theta_yesterday||^2  +  lam_smooth * sum_k (theta_notch_k - theta_notch_{k+1})^2

* ridge-to-prior: a bucket with no prints today inherits yesterday's level
  instead of collapsing to zero (a random-walk prior on the coefficients,
  i.e. a poor man's Kalman filter);
* fused notch smoothness: adjacent rating notches borrow strength, so a
  thinly-traded BBB+ is not estimated from three prints alone;
* Huber: a handful of off-market prints cannot drag the grid.
* sector x notch slopes: a sector repricing hits low-rated names harder than
  high-rated ones (credit beta rises with spread level - the empirical basis of
  duration-times-spread risk models), which a sector dummy alone cannot express.

The model is linear on purpose: it is extrapolation-safe under regime shifts
(trees are not), and it is the "market level" against which the ML layer
learns *residuals*.
"""

from __future__ import annotations

import numpy as np

from ..market.reference import N_NOTCHES, SECTORS, SENIORITIES
from .universe import StaticRows

__all__ = ["MATRIX_DIM", "matrix_design", "matrix_level", "fit_matrix", "MATRIX_COLUMNS"]

_N_SEC = len(SECTORS)
_N_SEN = len(SENIORITIES)
_NOTCH0 = 1
_SEC0 = _NOTCH0 + N_NOTCHES
_SEN0 = _SEC0 + _N_SEC
_TEN = _SEN0 + _N_SEN
_SXN = _TEN + 3
MATRIX_DIM = _SXN + _N_SEC
MATRIX_COLUMNS = (
    ["intercept"]
    + [f"notch_{k}" for k in range(1, N_NOTCHES + 1)]
    + [f"sector_{s}" for s in SECTORS]
    + [f"seniority_{s}" for s in SENIORITIES]
    + ["log1p_ttm", "log1p_ttm_x_notch", "log_size"]
    + [f"sector_{s}_x_notch" for s in SECTORS]
)


def matrix_design(st: StaticRows) -> np.ndarray:
    n = st.n
    X = np.zeros((n, MATRIX_DIM))
    rows = np.arange(n)
    X[:, 0] = 1.0
    X[rows, _NOTCH0 + np.clip(st.notch, 1, N_NOTCHES) - 1] = 1.0
    X[rows, _SEC0 + st.sector] = 1.0
    X[rows, _SEN0 + st.seniority] = 1.0
    lt = np.log1p(st.ttm)
    X[:, _TEN] = lt
    X[:, _TEN + 1] = lt * (st.notch - 5.0) / 5.0
    X[:, _TEN + 2] = st.log_size - np.log(200.0)
    X[rows, _SXN + st.sector] = (st.notch - 5.0) / 5.0
    return X


def matrix_level(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Row-wise ``X @ theta`` that is bitwise independent of batch composition.

    BLAS gemv blocks/vectorises differently depending on the number of rows, so
    ``X @ theta`` can differ in the last ULP for the same row valued alone vs in
    a batch. A per-row reduction makes valuations batch-invariant (tested)."""
    return (X * theta).sum(axis=1)


def _penalty(lam_prior: float, lam_smooth: float) -> np.ndarray:
    P = lam_prior * np.eye(MATRIX_DIM)
    D = np.zeros((N_NOTCHES - 1, MATRIX_DIM))
    for k in range(N_NOTCHES - 1):
        D[k, _NOTCH0 + k] = 1.0
        D[k, _NOTCH0 + k + 1] = -1.0
    return P + lam_smooth * D.T @ D


def fit_matrix(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    prior: np.ndarray,
    lam_prior: float = 2.0,
    lam_smooth: float = 4.0,
    huber_k: float = 1.345,
    n_iter: int = 5,
) -> np.ndarray:
    """Huber-IRLS weighted ridge shrinking toward ``prior`` (deterministic)."""
    if X.shape[0] == 0:
        return prior.copy()
    P = _penalty(lam_prior, lam_smooth)
    # The smoothness term penalises differences of theta itself, the prior term
    # penalises distance to yesterday: minimise
    #   sum w h(y - X theta) + lam_p|theta - prior|^2 + lam_s|D theta|^2
    # => (X'WX + P) theta = X'Wy + lam_p * prior
    lam_p_prior = lam_prior * prior
    theta = prior.copy()
    hw = np.ones_like(y)
    for _ in range(n_iter):
        ww = w * hw
        A = X.T @ (X * ww[:, None]) + P
        b = X.T @ (ww * y) + lam_p_prior
        theta = np.linalg.solve(A, b)
        r = y - X @ theta
        mad = np.median(np.abs(r - np.median(r))) * 1.4826
        scale = max(mad, 1.0)
        a = np.abs(r) / (huber_k * scale)
        hw = np.where(a <= 1.0, 1.0, 1.0 / np.maximum(a, 1e-12))
    return theta
