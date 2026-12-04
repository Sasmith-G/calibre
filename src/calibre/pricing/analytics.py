"""High-level analytics: spread <-> price/yield conversion with risk measures.

These are thin compositions of the kernels used by the inference engine and the
API. Spreads at this boundary are expressed in *basis points*.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cashflows import CashflowBatch
from .curve import NSSCurve, nss_zero
from .kernels import (
    price_from_zspread,
    yield_from_price,
    yield_risk,
    zspread_from_price,
    zspread_risk,
)

__all__ = ["SpreadValuation", "value_from_spread", "spread_from_clean", "price_bounds_from_spread"]


@dataclass(frozen=True)
class SpreadValuation:
    dirty: np.ndarray
    clean: np.ndarray
    accrued: np.ndarray
    ytm: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray
    spread_duration: np.ndarray
    cs01: np.ndarray  # price change per +1bp Z-spread, per 100 face (positive number)


def _zero_matrix(b: CashflowBatch, curve: NSSCurve | np.ndarray) -> np.ndarray:
    params = curve.params.as_array() if isinstance(curve, NSSCurve) else np.asarray(curve)
    return nss_zero(b.times, params)


def value_from_spread(b: CashflowBatch, curve, spread_bp) -> SpreadValuation:
    """Full valuation of each row at a given Z-spread (bp)."""
    zero = _zero_matrix(b, curve)
    s = np.asarray(spread_bp, dtype=np.float64) * 1e-4
    dirty = price_from_zspread(b, zero, s)
    ytm = yield_from_price(b, dirty).value
    yr = yield_risk(b, np.where(np.isfinite(ytm), ytm, 0.0))
    sdur, _ = zspread_risk(b, zero, s)
    return SpreadValuation(
        dirty=dirty,
        clean=dirty - b.accrued,
        accrued=b.accrued.copy(),
        ytm=ytm,
        modified_duration=np.where(np.isfinite(ytm), yr["modified"], np.nan),
        convexity=np.where(np.isfinite(ytm), yr["convexity"], np.nan),
        dv01=np.where(np.isfinite(ytm), yr["dv01"], np.nan),
        spread_duration=sdur,
        cs01=sdur * dirty * 1e-4,
    )


def spread_from_clean(b: CashflowBatch, curve, clean) -> tuple[np.ndarray, np.ndarray]:
    """Observed Z-spread (bp) implied by clean prices. Returns (spread_bp, ok)."""
    zero = _zero_matrix(b, curve)
    dirty = np.asarray(clean, dtype=np.float64) + b.accrued
    res = zspread_from_price(b, zero, dirty)
    return res.value * 1e4, res.converged


def price_bounds_from_spread(b: CashflowBatch, curve, lo_bp, hi_bp) -> tuple[np.ndarray, np.ndarray]:
    """Clean-price interval implied by a spread interval.

    Price is strictly decreasing in spread, so [s_lo, s_hi] maps exactly onto
    [P(s_hi), P(s_lo)] and the inclusion event {s in I} == {P(s) in P(I)}:
    coverage is preserved *exactly*. Infinite spread bounds map to the price
    limits 0 (s -> +inf) and +inf (s -> -inf).
    """
    zero = _zero_matrix(b, curve)
    lo_bp = np.asarray(lo_bp, dtype=np.float64)
    hi_bp = np.asarray(hi_bp, dtype=np.float64)
    finite_hi = np.isfinite(hi_bp)
    finite_lo = np.isfinite(lo_bp)
    p_low = np.where(
        finite_hi, price_from_zspread(b, zero, np.where(finite_hi, hi_bp, 0.0) * 1e-4) - b.accrued, -b.accrued
    )
    p_high = np.where(
        finite_lo, price_from_zspread(b, zero, np.where(finite_lo, lo_bp, 0.0) * 1e-4) - b.accrued, np.inf
    )
    return p_low, p_high
