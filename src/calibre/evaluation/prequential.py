"""Prequential (truth-free) calibration monitoring.

Every interval is scored against the print that arrived *after* it was issued.
This needs no simulator ground truth, so it runs on any user-supplied data set
and is the production monitoring signal.
"""

from __future__ import annotations

import numpy as np

from ..inference.conformal import METHODS, PRIMARY_METHOD
from ..inference.pipeline import PipelineResult
from ..inference.state import BAND_LABELS, LIQ_BUCKETS

__all__ = ["prequential_report"]


def prequential_report(res: PipelineResult) -> dict:
    """Coverage of realised accepted prints by the intervals issued *before* they
    printed - computable without any ground truth (what production monitors)."""
    m = res.predicted & res.accepted & np.isfinite(res.obs.spread_bp)
    y = res.obs.spread_bp
    levels = list(res.cfg.levels)
    out = {"n": int(m.sum()), "levels": levels, "methods": {}, "by_liquidity": {}, "daily": {}}
    for name in res.lo:
        hit = (res.lo[name][m] <= y[m, None]) & (y[m, None] <= res.hi[name][m])
        w = res.hi[name][m] - res.lo[name][m]
        out["methods"][name] = {"coverage": hit.mean(axis=0).round(4).tolist(),
                                "median_width_bp": [float(np.median(c[np.isfinite(c)])) if np.isfinite(c).any() else None
                                                    for c in w.T],
                                "description": METHODS[name].description}
    hitp = (res.lo[PRIMARY_METHOD] <= y[:, None]) & (y[:, None] <= res.hi[PRIMARY_METHOD])
    for g, lab in enumerate(LIQ_BUCKETS):
        mg = m & (res.liq_bucket == g)
        out["by_liquidity"][lab] = {"n": int(mg.sum()), "coverage": hitp[mg].mean(axis=0).round(4).tolist() if mg.any() else None}
    j = levels.index(0.9) if 0.9 in levels else 0
    D = res.days.shape[0]
    for name in ("calibre", "mondrian_norm", "gaussian"):
        if name not in res.lo:
            continue
        hit = (res.lo[name][:, j] <= y) & (y <= res.hi[name][:, j])
        s = np.bincount(res.obs.day_idx[m], weights=hit[m].astype(float), minlength=D)
        c = np.bincount(res.obs.day_idx[m], minlength=D).astype(float)
        roll_s = np.convolve(s, np.ones(20), "full")[:D]
        roll_c = np.convolve(c, np.ones(20), "full")[:D]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(roll_c > 30, roll_s / roll_c, np.nan)
        out["daily"][name] = [None if not np.isfinite(v) else round(float(v), 4) for v in r]
    out["days"] = [str(d) for d in res.days]
    # one ACI tracker per (rating band x liquidity) cell; summarise per rating band
    ap = res.alpha_path[PRIMARY_METHOD][:, :, j].reshape(res.days.shape[0], len(BAND_LABELS), len(LIQ_BUCKETS))
    fin = np.isfinite(ap)
    cnt = fin.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):  # explicit masked mean: no empty-slice warnings
        band_mean = np.where(cnt > 0, np.where(fin, ap, 0.0).sum(axis=2) / cnt, np.nan)
    out["aci_alpha_90"] = {lab: [None if not np.isfinite(v) else round(float(v), 5) for v in band_mean[:, b]]
                           for b, lab in enumerate(BAND_LABELS)}
    p = res.pvalue[m]
    p = p[np.isfinite(p)]
    out["pvalue_hist"] = (np.histogram(p, bins=10, range=(0, 1))[0] / max(p.size, 1)).round(4).tolist()
    out["snapshots"] = [{"version": s.version, "n_train": s.n_train, "n_calib": s.n_calib} for s in res.snapshots]
    return out
