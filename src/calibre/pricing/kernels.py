"""Vectorised price <-> yield / Z-spread kernels with provable convergence.

For a bond with non-negative cash flows, dirty price as a function of Z-spread
``P(s) = sum_i CF_i exp(-(z_i + s) t_i)`` and of yield
``P(y) = sum_i CF_i (1 + y/f)^(-p_i)`` is strictly decreasing and strictly
convex. For such functions Newton's method converges monotonically from any
start to the left of the root, and from the right after at most one step it
lands left of it. We still guard every iteration with a bracket (clip into
[lo, hi]) and finish unconverged rows with vectorised bisection, so the solver
is total: it either returns a root to tolerance or NaN with ``converged=False``
when the target price is outside the attainable range (e.g. a fat-finger print).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cashflows import CashflowBatch

__all__ = [
    "price_from_zspread",
    "zspread_from_price",
    "price_from_yield",
    "yield_from_price",
    "zspread_risk",
    "yield_risk",
    "SolveResult",
    "SPREAD_BOUNDS",
    "YIELD_BOUNDS",
]

SPREAD_BOUNDS = (-0.30, 5.0)  # continuous-compounding spread, decimal
YIELD_BOUNDS = (-0.50, 10.0)
PRICE_TOL = 1e-10
MAX_NEWTON = 60
MAX_BISECT = 200


@dataclass(frozen=True)
class SolveResult:
    value: np.ndarray
    converged: np.ndarray
    iterations: int


# ---------------------------------------------------------------- Z-spread


def _z_terms(b: CashflowBatch, zero: np.ndarray, s: np.ndarray):
    e = np.exp(-(zero + s[:, None]) * b.times) * b.mask
    pv = b.amounts * e
    return pv


def price_from_zspread(b: CashflowBatch, zero: np.ndarray, s) -> np.ndarray:
    """Dirty price per 100 given zero rates (n, m) and spreads (n,)."""
    s = np.broadcast_to(np.asarray(s, dtype=np.float64), (b.n,))
    return _z_terms(b, zero, s).sum(axis=1)


def zspread_risk(b: CashflowBatch, zero: np.ndarray, s) -> tuple[np.ndarray, np.ndarray]:
    """(spread duration, spread convexity) - derivatives of log price wrt s."""
    s = np.broadcast_to(np.asarray(s, dtype=np.float64), (b.n,))
    pv = _z_terms(b, zero, s)
    p = pv.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        dur = (pv * b.times).sum(axis=1) / p
        cvx = (pv * b.times**2).sum(axis=1) / p
    return dur, cvx


def _solve_monotone_decreasing(price_fn, deriv_fn, target, x0, lo, hi) -> SolveResult:
    n = target.shape[0]
    x = np.clip(np.where(np.isfinite(x0), x0, 0.0), lo, hi).astype(np.float64)
    p_lo = price_fn(np.full(n, lo))
    p_hi = price_fn(np.full(n, hi))
    attainable = np.isfinite(target) & (target <= p_lo) & (target >= p_hi) & (target > 0)
    done = ~attainable
    converged = np.zeros(n, dtype=bool)
    it = 0
    for it in range(1, MAX_NEWTON + 1):
        active = ~done
        if not active.any():
            break
        p = price_fn(x)
        d = deriv_fn(x)  # dP/dx < 0
        f = p - target
        ok_now = active & (np.abs(f) <= PRICE_TOL * np.maximum(1.0, target))
        converged |= ok_now
        done |= ok_now
        step_rows = active & ~ok_now & (d < 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_new = np.where(step_rows, x - f / d, x)
        x = np.clip(x_new, lo, hi)
    # Bisection fallback for attainable rows Newton did not finish.
    rem = attainable & ~converged
    if rem.any():
        a = np.full(n, lo)
        bnd = np.full(n, hi)
        for _ in range(MAX_BISECT):
            mid = 0.5 * (a + bnd)
            pm = price_fn(mid)
            go_right = pm > target  # price too high -> need larger x
            a = np.where(rem & go_right, mid, a)
            bnd = np.where(rem & ~go_right, mid, bnd)
            if np.all((bnd - a)[rem] < 1e-14):
                break
        x = np.where(rem, 0.5 * (a + bnd), x)
        p = price_fn(x)
        converged |= rem & (np.abs(p - target) <= 1e-8 * np.maximum(1.0, target))
    value = np.where(converged, x, np.nan)
    return SolveResult(value=value, converged=converged, iterations=it)


def zspread_from_price(
    b: CashflowBatch, zero: np.ndarray, dirty, s0=None
) -> SolveResult:
    """Continuous-compounding Z-spread that reprices each row to ``dirty``."""
    target = np.broadcast_to(np.asarray(dirty, dtype=np.float64), (b.n,)).copy()
    x0 = np.full(b.n, 0.01) if s0 is None else np.broadcast_to(np.asarray(s0, float), (b.n,))

    def price(s):
        return _z_terms(b, zero, s).sum(axis=1)

    def deriv(s):
        return -(_z_terms(b, zero, s) * b.times).sum(axis=1)

    target = np.where(b.valid, target, np.nan)
    return _solve_monotone_decreasing(price, deriv, target, x0, *SPREAD_BOUNDS)


# ---------------------------------------------------------------- Yield


def _y_terms(b: CashflowBatch, y: np.ndarray):
    f = b.comp_freq
    per = b.yield_periods
    base = np.log1p(y / f)
    disc = np.exp(-per * base[:, None]) * b.mask
    return b.amounts * disc, f, per, base


def price_from_yield(b: CashflowBatch, y) -> np.ndarray:
    y = np.broadcast_to(np.asarray(y, dtype=np.float64), (b.n,))
    return _y_terms(b, y)[0].sum(axis=1)


def yield_risk(b: CashflowBatch, y) -> dict[str, np.ndarray]:
    """Macaulay / modified duration, convexity and DV01 (per 100 face)."""
    y = np.broadcast_to(np.asarray(y, dtype=np.float64), (b.n,))
    pv, f, per, base = _y_terms(b, y)
    p = pv.sum(axis=1)
    one_plus = 1.0 + y / f
    with np.errstate(divide="ignore", invalid="ignore"):
        mac = (pv * per).sum(axis=1) / f / p
        mod = mac / one_plus
        cvx = (pv * per * (per + 1)).sum(axis=1) / (f**2 * one_plus**2) / p
    return {"dirty": p, "macaulay": mac, "modified": mod, "convexity": cvx, "dv01": mod * p * 1e-4}


def yield_from_price(b: CashflowBatch, dirty, y0=None) -> SolveResult:
    """Yield to maturity (compounded at coupon frequency; annual for zeros)."""
    target = np.broadcast_to(np.asarray(dirty, dtype=np.float64), (b.n,)).copy()
    target = np.where(b.valid, target, np.nan)
    if y0 is None:
        # Classic approximation (C + (F-P)/T) / ((F+P)/2) as a starting point.
        T = np.where(b.mask, b.times, 0.0).max(axis=1)
        T = np.where(T > 0, T, 1.0)
        cpn = np.where(b.mask, b.amounts, 0.0).sum(axis=1)
        x0 = ((cpn - 100.0) / T + (100.0 - target) / T) / ((100.0 + target) / 2.0)
        x0 = np.where(np.isfinite(x0), np.clip(x0, -0.2, 2.0), 0.05)
    else:
        x0 = np.broadcast_to(np.asarray(y0, float), (b.n,))

    def price(y):
        return _y_terms(b, y)[0].sum(axis=1)

    def deriv(y):
        pv, f, per, base = _y_terms(b, y)
        return -(pv * per).sum(axis=1) / (f * (1.0 + y / f))

    return _solve_monotone_decreasing(price, deriv, target, x0, *YIELD_BOUNDS)
