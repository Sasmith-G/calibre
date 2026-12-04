import numpy as np

from calibre.inference.matrix import MATRIX_DIM, fit_matrix, matrix_design
from calibre.inference.universe import StaticRows


def _rows(n, rng, notch=None, sector=None):
    return StaticRows(
        bond_idx=np.arange(n), issuer_idx=np.arange(n) % 7,
        sector=rng.integers(0, 7, n) if sector is None else np.full(n, sector),
        seniority=rng.integers(0, 3, n),
        notch=rng.integers(1, 11, n) if notch is None else np.full(n, notch),
        ttm=rng.uniform(0.3, 15, n), log_size=np.log(rng.uniform(50, 2000, n)), coupon=np.full(n, 0.08),
    )


def test_design_shape_and_one_hot_rows():
    rng = np.random.default_rng(0)
    X = matrix_design(_rows(50, rng))
    assert X.shape == (50, MATRIX_DIM)
    assert np.all(X[:, 1:11].sum(axis=1) == 1) and np.all(X[:, 11:18].sum(axis=1) == 1)


def test_recovers_generating_grid_and_is_robust_to_outliers():
    rng = np.random.default_rng(1)
    st = _rows(3000, rng)
    X = matrix_design(st)
    theta_true = rng.normal(0, 30, MATRIX_DIM)
    y = X @ theta_true + rng.normal(0, 3, 3000)
    y_bad = y.copy()
    y_bad[:60] += 800.0  # 2% gross outliers
    th = fit_matrix(X, y_bad, np.ones(3000), np.zeros(MATRIX_DIM), lam_prior=1e-3, lam_smooth=1e-3)
    pred_err = np.abs(X[60:] @ th - X[60:] @ theta_true)
    assert np.median(pred_err) < 1.0  # Huber IRLS ignores the 800bp prints


def test_unobserved_bucket_inherits_prior():
    rng = np.random.default_rng(2)
    prior = rng.normal(0, 30, MATRIX_DIM)
    st = _rows(400, rng, notch=3)  # only AA prints today
    X = matrix_design(st)
    y = X @ prior + 25.0  # market moved +25bp
    th = fit_matrix(X, y, np.ones(400), prior, lam_prior=2.0, lam_smooth=0.0)
    bbb = _rows(1, np.random.default_rng(3), notch=9)
    # untraded BBB bucket keeps its relative level to the prior and picks up the common move
    moved = (matrix_design(bbb) @ th - matrix_design(bbb) @ prior)[0]
    assert 10.0 < moved < 40.0


def test_empty_window_returns_prior_copy():
    prior = np.arange(MATRIX_DIM, dtype=float)
    out = fit_matrix(np.zeros((0, MATRIX_DIM)), np.zeros(0), np.zeros(0), prior)
    assert np.array_equal(out, prior) and out is not prior


def test_fit_is_deterministic():
    rng = np.random.default_rng(4)
    st = _rows(500, rng)
    X = matrix_design(st)
    y = rng.normal(200, 50, 500)
    a = fit_matrix(X, y, np.ones(500), np.zeros(MATRIX_DIM))
    b = fit_matrix(X, y, np.ones(500), np.zeros(MATRIX_DIM))
    assert np.array_equal(a, b)
