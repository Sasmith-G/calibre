"""Walk-forward backtest: run the production pipeline, score it against truth.

Evaluation population: prints the engine *predicted* (made after the first
model deployment) that are *genuine* according to the simulator. Using the
engine's own filter to choose the scored population would let a filter that
drops hard prints inflate coverage, so we do not. Coverage over all prints
(contaminated included) is reported alongside.
"""

from __future__ import annotations

import time
from dataclasses import asdict

import numpy as np

from ..inference.config import EngineConfig
from ..inference.conformal import METHODS, PRIMARY_METHOD
from ..inference.pipeline import PipelineResult, StreamingPipeline
from ..inference.state import BAND_LABELS, LIQ_BUCKETS, band_of_notch
from ..market.reference import RATING_BANDS
from ..market.simulator import MarketConfig, SimulationResult, simulate
from ..pricing.analytics import price_bounds_from_spread, value_from_spread
from ..pricing.cashflows import build_batch
from .metrics import coverage, interval_score, point_metrics, pvalue_uniformity, rolling_mean, wilson_interval

__all__ = ["run_backtest", "evaluate", "COVERAGE_TOLERANCE"]

COVERAGE_TOLERANCE = 0.03  # |empirical - nominal| gate at the 90% level (every scenario)


def _cov_block(lo, hi, y, levels):
    cov = coverage(lo, hi, y)
    n = y.shape[0]
    out = []
    for j, lv in enumerate(levels):
        k = int(round(cov[j] * n)) if n else 0
        ci = wilson_interval(k, n)
        finite = np.isfinite(lo[:, j]) & np.isfinite(hi[:, j])
        w = (hi[:, j] - lo[:, j])[finite]
        out.append({
            "level": lv, "coverage": float(cov[j]) if n else None,
            "ci95": [round(ci[0], 4), round(ci[1], 4)] if n else None,
            "median_width_bp": float(np.median(w)) if w.size else None,
            "mean_width_bp": float(np.mean(w)) if w.size else None,
            "unbounded": int((~finite).sum()),
        })
    # Interval score is reported over bounded intervals only; unbounded ones are
    # counted separately (an infinite score would swamp the mean).
    bounded = np.isfinite(lo).all(axis=1) & np.isfinite(hi).all(axis=1)
    return {"n": int(n), "levels": out, "n_bounded": int(bounded.sum()),
            "interval_score": interval_score(lo[bounded], hi[bounded], y[bounded], levels).round(3).tolist()
            if bounded.any() else None}


def _invariants(res: PipelineResult, m: np.ndarray, levels) -> list[dict]:
    checks = []
    yh, sg = res.yhat[m], res.sigma[m]
    checks.append({"name": "finite point & scale on every prediction",
                   "passed": bool(np.isfinite(yh).all() and np.isfinite(sg).all() and (sg > 0).all())})
    for name in res.lo:
        lo, hi = res.lo[name][m], res.hi[name][m]
        nested = bool(np.all(lo[:, 1:] <= lo[:, :-1] + 1e-9) and np.all(hi[:, 1:] >= hi[:, :-1] - 1e-9))
        contains = bool(np.all((lo <= yh[:, None] + 1e-9) & (yh[:, None] <= hi + 1e-9)))
        checks.append({"name": f"[{name}] intervals nested across levels", "passed": nested})
        checks.append({"name": f"[{name}] point estimate inside every interval", "passed": contains})
    # spread -> price monotone mapping parity on a deterministic sample
    idx = np.flatnonzero(m)[:: max(1, int(m.sum()) // 400)][:400]
    uni, obs = res.universe, res.obs
    cb = build_batch([uni.schedules[b] for b in obs.bond_idx[idx]], obs.settle[idx])
    params = res.curves.params[obs.day_idx[idx]]
    j = levels.index(0.9) if 0.9 in levels else len(levels) // 2
    lo_s, hi_s = res.lo[PRIMARY_METHOD][idx, j], res.hi[PRIMARY_METHOD][idx, j]
    p_lo, p_hi = price_bounds_from_spread(cb, params, lo_s, hi_s)
    y = obs.spread_bp[idx]
    ok = np.isfinite(y)
    p_y = value_from_spread(cb.take(np.flatnonzero(ok)), params[ok], y[ok]).clean
    in_s = (lo_s[ok] <= y[ok]) & (y[ok] <= hi_s[ok])
    in_p = (p_lo[ok] - 1e-9 <= p_y) & (p_y <= p_hi[ok] + 1e-9)
    checks.append({"name": "spread-interval and price-interval inclusion identical (coverage parity)",
                   "passed": bool(np.array_equal(in_s, in_p)), "n": int(ok.sum())})
    return checks


def evaluate(sim: SimulationResult, res: PipelineResult, wall_seconds: float | None = None) -> dict:
    cfg = res.cfg
    levels = list(cfg.levels)
    obs, truth = res.obs, sim.truth
    tids = obs.trade_id
    contam = truth.trade_contaminated.reindex(tids).to_numpy(dtype=bool)
    fair_t = truth.trade_true_spread.reindex(tids).to_numpy(dtype=np.float64)
    y = obs.spread_bp
    pred = res.predicted & np.isfinite(y)
    m = pred & ~contam  # scored population
    j90 = levels.index(0.9) if 0.9 in levels else len(levels) // 2

    report: dict = {
        "scenario": sim.config.scenario,
        "scenario_description": sim.config.spec.description,
        "seed": sim.config.seed,
        "data": {"n_days": int(res.days.shape[0]), "n_bonds": res.universe.n_bonds,
                 "n_issuers": res.universe.n_issuers, "n_prints": int(y.shape[0]),
                 "n_scored": int(m.sum()), "n_contaminated": int(contam.sum()),
                 "n_snapshots": len(res.snapshots)},
        "engine_config": asdict(cfg),
        "timings_s": {k: round(v, 3) for k, v in res.timings.items()},
    }
    if wall_seconds is not None:
        report["timings_s"]["wall_incl_simulation"] = round(wall_seconds, 3)
    report["curve_fit"] = {"rmse_bp_mean": float(res.curves.rmse_bp.mean()),
                           "rmse_bp_max": float(res.curves.rmse_bp.max()),
                           "max_abs_bp": float(res.curves.max_abs_bp.max())}
    rej = ~res.accepted
    report["print_filter"] = {
        "rejected": int(rej.sum()),
        "contaminated_caught": int((rej & contam).sum()),
        "recall": float((rej & contam).sum() / max(contam.sum(), 1)),
        "precision": float((rej & contam).sum() / max(rej.sum(), 1)),
        "genuine_rejected_rate": float((rej & ~contam).sum() / max((~contam).sum(), 1)),
    }

    # ------------------------------------------------------------- point accuracy (prints)
    pts = {}
    for name, est in (("matrix", res.matrix), ("carry_forward", res.carry), ("calibre", res.yhat)):
        pts[name] = {"vs_observed": point_metrics(est[m], y[m]), "vs_fair_value": point_metrics(est[m], fair_t[m])}
    report["point_accuracy_prints"] = pts
    by_liq = {}
    for b, lab in enumerate(LIQ_BUCKETS):
        mb = m & (res.liq_bucket == b)
        by_liq[lab] = {n: point_metrics(e[mb], fair_t[mb])["mae"] for n, e in
                       (("matrix", res.matrix), ("carry_forward", res.carry), ("calibre", res.yhat))}
        by_liq[lab]["n"] = int(mb.sum())
    report["point_mae_vs_fair_by_liquidity"] = by_liq

    # ------------------------------------------------------------- universe (incl. never-traded)
    uv = res.universe_valuations
    if uv is not None:
        fair = truth.fair_spread
        ok = np.isfinite(uv["yhat"])
        ever = np.zeros(res.universe.n_bonds, dtype=bool)
        ever[obs.bond_idx[res.accepted]] = True
        u = {}
        for b, lab in enumerate(LIQ_BUCKETS):
            mb = ok & (uv["liq"] == b)
            u[lab] = {"n_bond_days": int(mb.sum())}
            for n in ("matrix", "carry", "yhat"):
                u[lab][{"yhat": "calibre", "carry": "carry_forward"}.get(n, n)] = float(
                    np.mean(np.abs(uv[n][mb] - fair[mb]))) if mb.any() else None
        never = ok & ~ever[:, None]
        u["never_traded_bonds"] = {"n_bonds": int((~ever).sum()), "n_bond_days": int(never.sum()),
                                   "calibre": float(np.mean(np.abs(uv["yhat"][never] - fair[never]))) if never.any() else None,
                                   "matrix": float(np.mean(np.abs(uv["matrix"][never] - fair[never]))) if never.any() else None}
        lo9, hi9 = uv["lo"][..., j90], uv["hi"][..., j90]
        u["fair_value_inside_90pct_interval"] = float(np.mean((lo9[ok] <= fair[ok]) & (fair[ok] <= hi9[ok])))
        report["universe_daily_mae_vs_fair_bp"] = u

    # ------------------------------------------------------------- intervals
    iv = {}
    for name in res.lo:
        iv[name] = {"description": METHODS[name].description,
                    "genuine_prints": _cov_block(res.lo[name][m], res.hi[name][m], y[m], levels),
                    "all_prints": _cov_block(res.lo[name][pred], res.hi[name][pred], y[pred], levels)}
    report["intervals"] = iv
    prim_lo, prim_hi = res.lo[PRIMARY_METHOD], res.hi[PRIMARY_METHOD]
    cond = {"liquidity": {}, "rating_band": {}}
    for b, lab in enumerate(LIQ_BUCKETS):
        mb = m & (res.liq_bucket == b)
        cond["liquidity"][lab] = _cov_block(prim_lo[mb], prim_hi[mb], y[mb], levels)
    bands = band_of_notch(res.notch)
    for b, lab in enumerate(RATING_BANDS):
        mb = m & (bands == b)
        cond["rating_band"][lab] = _cov_block(prim_lo[mb], prim_hi[mb], y[mb], levels)
    report["conditional_coverage_calibre"] = cond

    # ------------------------------------------------------------- regime / ACI ablation
    days = res.days
    D = days.shape[0]
    day_cov = {}
    for name in (PRIMARY_METHOD, "mondrian_norm"):
        if name not in res.lo:
            continue
        hit = (res.lo[name][:, j90] <= y) & (y <= res.hi[name][:, j90])
        s = np.bincount(res.obs.day_idx[m], weights=hit[m].astype(float), minlength=D)
        c = np.bincount(res.obs.day_idx[m], minlength=D).astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            daily = np.where(c > 0, s / c, np.nan)
        day_cov[name] = daily
    sw = truth.shock_window
    if sw is not None:
        periods = {"pre_event": (0, sw[0] - 1), "event_window": sw, "post_event": (sw[1] + 1, D - 1)}
        reg = {}
        for pname, (a, b) in periods.items():
            mm = m & (obs.day_idx >= a) & (obs.day_idx <= b)
            reg[pname] = {n: _cov_block(res.lo[n][mm], res.hi[n][mm], y[mm], levels)["levels"][j90]["coverage"]
                          for n in ("calibre", "mondrian_norm", "split_norm", "gaussian") if n in res.lo}
            reg[pname]["n"] = int(mm.sum())
        report["regime_coverage_90"] = reg
    report["timeseries"] = {
        "days": [str(d) for d in days],
        "rolling20_coverage90": {k: [None if not np.isfinite(v) else round(float(v), 4) for v in rolling_mean(dc, 20)]
                                 for k, dc in day_cov.items()},
        "aci_alpha_90_by_cell": {
            f"{BAND_LABELS[g // len(LIQ_BUCKETS)]}/{LIQ_BUCKETS[g % len(LIQ_BUCKETS)]}":
                [None if not np.isfinite(v) else round(float(v), 5) for v in res.alpha_path[PRIMARY_METHOD][:, g, j90]]
            for g in range(res.alpha_path[PRIMARY_METHOD].shape[1])},
        "shock_window": list(sw) if sw else None,
    }
    report["pvalue_uniformity_calibre"] = pvalue_uniformity(res.pvalue[m])
    report["snapshots"] = [{"version": s.version, "n_train": s.n_train, "n_calib": s.n_calib,
                            "calib_days": list(s.calib_days), "fit_seconds": round(s.fit_seconds, 3),
                            "oof_mae_bp": round(s.model.oof_mae, 3)} for s in res.snapshots]

    checks = _invariants(res, pred, levels)
    cov90 = iv[PRIMARY_METHOD]["genuine_prints"]["levels"][j90]["coverage"]
    gate = {"name": f"statistical gate: |coverage90 - 0.90| <= {COVERAGE_TOLERANCE}", "value": cov90,
            "passed": bool(cov90 is not None and abs(cov90 - 0.9) <= COVERAGE_TOLERANCE), "enforced": True}
    checks.append(gate)
    report["invariants"] = checks
    report["passed"] = all(c["passed"] for c in checks if c.get("enforced", True))
    return report


def run_backtest(scenario: str = "base", seed: int = 7, cfg: EngineConfig | None = None,
                 market_overrides: dict | None = None, n_days: int = 250, n_issuers: int = 140,
                 value_universe: bool = True) -> tuple[dict, PipelineResult, SimulationResult]:
    cfg = cfg or EngineConfig()
    t0 = time.perf_counter()
    sim = simulate(MarketConfig(seed=seed, scenario=scenario, n_days=n_days, n_issuers=n_issuers,
                                overrides=market_overrides or {}))
    res = StreamingPipeline(sim.data, cfg, value_universe_daily=value_universe).run()
    report = evaluate(sim, res, wall_seconds=time.perf_counter() - t0)
    return report, res, sim
