"""Scoring rules and statistical summaries for point and interval forecasts."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import kstest

__all__ = [
    "wilson_interval",
    "coverage",
    "interval_score",
    "point_metrics",
    "pvalue_uniformity",
    "rolling_mean",
]


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (well-behaved near 0/1)."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def coverage(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-level empirical coverage; lo/hi are (n, L)."""
    if y.shape[0] == 0:
        return np.full(lo.shape[1], np.nan)
    return ((lo <= y[:, None]) & (y[:, None] <= hi)).mean(axis=0)


def interval_score(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, levels) -> np.ndarray:
    """Mean Winkler / interval score (Gneiting & Raftery 2007): proper, lower is better."""
    alpha = 1.0 - np.asarray(levels)
    yy = y[:, None]
    width = hi - lo
    pen = (2.0 / alpha) * ((lo - yy) * (yy < lo) + (yy - hi) * (yy > hi))
    return np.mean(width + pen, axis=0)


def point_metrics(est: np.ndarray, y: np.ndarray) -> dict[str, float]:
    e = est - y
    if e.shape[0] == 0:
        return {"n": 0, "mae": math.nan, "rmse": math.nan, "median_ae": math.nan, "bias": math.nan}
    return {
        "n": int(e.shape[0]),
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "median_ae": float(np.median(np.abs(e))),
        "p95_ae": float(np.quantile(np.abs(e), 0.95)),
        "bias": float(np.mean(e)),
    }


def pvalue_uniformity(p: np.ndarray) -> dict[str, float]:
    """KS distance of conformal p-values from U(0,1) and a 10-bin histogram."""
    p = p[np.isfinite(p)]
    if p.shape[0] == 0:
        return {"ks": math.nan, "ks_pvalue": math.nan, "hist": []}
    res = kstest(p, "uniform")
    hist, _ = np.histogram(p, bins=10, range=(0, 1))
    return {"ks": float(res.statistic), "ks_pvalue": float(res.pvalue),
            "hist": (hist / p.shape[0]).round(4).tolist()}


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    out = np.full(x.shape[0], np.nan)
    ok = np.isfinite(x)
    c = np.cumsum(np.where(ok, x, 0.0))
    n = np.cumsum(ok)
    for i in range(x.shape[0]):
        j = max(0, i - window + 1)
        cnt = n[i] - (n[j - 1] if j > 0 else 0)
        if cnt > 0:
            out[i] = (c[i] - (c[j - 1] if j > 0 else 0.0)) / cnt
    return out
