"""Nelson-Siegel-Svensson sovereign zero curve and its calibration.

The CCIL / FIMMDA G-sec valuation curve in India is an NSS curve, so the
risk-free leg is fitted the same way. Rates are continuously compounded.

    z(t) = b0 + b1*L1(t) + b2*(L1(t) - e^{-t/tau1}) + b3*(L2(t) - e^{-t/tau2})
    L_k(t) = (1 - e^{-t/tau_k}) / (t/tau_k)        (-> 1 as t -> 0)

Calibration minimises *yield-equivalent* pricing errors (price error divided by
dollar duration) so long and short bonds are weighted comparably. NSS is not
convex in (tau1, tau2), so the cold start is a deterministic multi-start grid;
subsequent days warm-start from the previous day's parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .cashflows import CashflowBatch
from .kernels import price_from_zspread, yield_risk, yield_from_price

__all__ = ["NSSParams", "nss_zero", "NSSCurve", "CurveFit", "fit_nss"]

_TAU1_BOUNDS = (0.1, 6.0)
_TAU2_BOUNDS = (6.0, 30.0)


@dataclass(frozen=True)
class NSSParams:
    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    def as_array(self) -> np.ndarray:
        return np.array([self.beta0, self.beta1, self.beta2, self.beta3, self.tau1, self.tau2])

    @classmethod
    def from_array(cls, a) -> "NSSParams":
        a = [float(x) for x in a]
        return cls(*a)


def _loading(t: np.ndarray, tau) -> np.ndarray:
    x = t / tau
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(x > 1e-8, -np.expm1(-x) / x, 1.0 - 0.5 * x)
    return out


def nss_zero(t, params) -> np.ndarray:
    """Zero rate at maturities ``t``. ``params`` is (6,) or row-wise (n, 6)
    broadcasting against ``t`` of shape (n, m)."""
    t = np.asarray(t, dtype=np.float64)
    p = np.asarray(params, dtype=np.float64)
    if p.ndim == 2:
        b0, b1, b2, b3, t1, t2 = (p[:, i][:, None] for i in range(6))
    else:
        b0, b1, b2, b3, t1, t2 = p
    t = np.maximum(t, 0.0)
    l1 = _loading(t, t1)
    l2 = _loading(t, t2)
    return b0 + b1 * l1 + b2 * (l1 - np.exp(-t / t1)) + b3 * (l2 - np.exp(-t / t2))


@dataclass(frozen=True)
class NSSCurve:
    params: NSSParams

    def zero_rate(self, t) -> np.ndarray:
        return nss_zero(t, self.params.as_array())

    def discount(self, t) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        return np.exp(-self.zero_rate(t) * t)

    def par_yield(self, tenor: float, freq: int = 2) -> float:
        """Par yield (compounded at ``freq``) for a hypothetical bond of ``tenor`` years."""
        n = max(int(round(tenor * freq)), 1)
        ts = np.arange(1, n + 1) / freq
        df = self.discount(ts)
        return float(freq * (1.0 - df[-1]) / df.sum())


@dataclass(frozen=True)
class CurveFit:
    curve: NSSCurve
    rmse_bp: float
    max_abs_bp: float
    n_bonds: int
    success: bool


def _residual_bp(theta, b: CashflowBatch, dirty, scale):
    zero = nss_zero(b.times, theta)
    model = price_from_zspread(b, zero, 0.0)
    return (model - dirty) / scale * 1e4


def fit_nss(b: CashflowBatch, dirty: np.ndarray, init: NSSParams | None = None) -> CurveFit:
    """Calibrate NSS to benchmark dirty prices (all rows share one settlement)."""
    dirty = np.asarray(dirty, dtype=np.float64)
    if b.n < 6:
        raise ValueError("need at least 6 benchmark bonds to fit 6 NSS parameters")
    y = yield_from_price(b, dirty)
    if not y.converged.all():
        raise ValueError("benchmark prices are not attainable - check quotes")
    risk = yield_risk(b, y.value)
    scale = risk["modified"] * dirty  # price change per unit yield
    long_y = float(np.median(y.value[np.argsort(-b.times.max(axis=1))[:3]]))
    short_y = float(np.median(y.value[np.argsort(b.times.max(axis=1))[:3]]))
    lo = [-0.10, -0.30, -0.50, -0.50, _TAU1_BOUNDS[0], _TAU2_BOUNDS[0]]
    hi = [0.40, 0.30, 0.50, 0.50, _TAU1_BOUNDS[1], _TAU2_BOUNDS[1]]

    starts: list[np.ndarray] = []
    if init is not None:
        starts.append(np.clip(init.as_array(), lo, hi))
    else:
        for t1 in (0.5, 1.5, 3.0):
            for t2 in (8.0, 15.0):
                starts.append(np.array([long_y, short_y - long_y, 0.0, 0.0, t1, t2]))
    best = None
    for x0 in starts:
        x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
        res = least_squares(
            _residual_bp, x0, bounds=(lo, hi), args=(b, dirty, scale),
            method="trf", x_scale=[0.01, 0.01, 0.01, 0.01, 1.0, 1.0], max_nfev=400,
        )
        if best is None or res.cost < best.cost:
            best = res
    assert best is not None
    resid = best.fun
    return CurveFit(
        curve=NSSCurve(NSSParams.from_array(best.x)),
        rmse_bp=float(np.sqrt(np.mean(resid**2))),
        max_abs_bp=float(np.max(np.abs(resid))),
        n_bonds=b.n,
        success=bool(best.success),
    )
