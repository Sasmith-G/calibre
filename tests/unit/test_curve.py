import datetime as dt

import numpy as np
import pytest

from calibre.pricing.bond import Bond
from calibre.pricing.cashflows import build_batch
from calibre.pricing.curve import NSSCurve, NSSParams, fit_nss, nss_zero
from calibre.pricing.daycount import DayCount
from calibre.pricing.kernels import price_from_zspread

D = dt.date
TRUE = NSSParams(0.0712, -0.0135, -0.018, 0.011, 1.3, 11.0)
SETTLE = np.datetime64("2025-04-08")
TENORS = [0.5, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 20, 25, 30]


def _benchmarks():
    bonds = []
    for i, t in enumerate(TENORS):
        mat = D(2025, 4, 8) + dt.timedelta(days=int(t * 365.25) + 17 * i)
        iss = mat - dt.timedelta(days=int(max(t, 1) * 365.25) + 400)
        bonds.append(Bond(f"G{i}", iss, mat, 0.065 + 0.001 * i, 2, DayCount.THIRTY_360))
    cb = build_batch([b.schedule for b in bonds], np.full(len(bonds), SETTLE))
    dirty = price_from_zspread(cb, nss_zero(cb.times, TRUE.as_array()), 0.0)
    return cb, dirty


def test_nss_short_end_limit_is_b0_plus_b1():
    c = NSSCurve(TRUE)
    assert float(c.zero_rate(np.array([0.0]))[0]) == pytest.approx(TRUE.beta0 + TRUE.beta1, abs=1e-12)
    assert float(c.discount(np.array([0.0]))[0]) == 1.0


def test_fit_recovers_true_curve_cold_start():
    cb, dirty = _benchmarks()
    fit = fit_nss(cb, dirty)
    assert fit.success and fit.rmse_bp < 0.05
    grid = np.linspace(0.25, 30, 120)
    err_bp = (NSSCurve(fit.curve.params).zero_rate(grid) - NSSCurve(TRUE).zero_rate(grid)) * 1e4
    assert np.max(np.abs(err_bp)) < 1.0  # sub-basis-point recovery across the curve


def test_fit_warm_start_and_noise_robustness():
    cb, dirty = _benchmarks()
    rng = np.random.default_rng(7)
    noisy = dirty * (1 + rng.normal(0, 2e-5, dirty.shape))
    fit = fit_nss(cb, noisy, init=NSSParams(0.07, -0.01, 0.0, 0.0, 1.0, 10.0))
    assert fit.rmse_bp < 1.0


def test_fit_rejects_underdetermined_input():
    cb, dirty = _benchmarks()
    with pytest.raises(ValueError):
        fit_nss(cb.take(np.arange(4)), dirty[:4])


def test_par_yield_is_sensible():
    c = NSSCurve(TRUE)
    py10 = c.par_yield(10)
    assert 0.05 < py10 < 0.09
