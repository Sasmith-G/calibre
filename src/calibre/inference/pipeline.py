"""Walk-forward streaming pipeline (shared by the backtester and the service).

For each business day t, strictly in order:

  1. build features for day-t prints from state as of close t-1     (no look-ahead)
  2. predict + issue intervals with the deployed snapshot           (prequential)
  3. screen prints (fat-finger filter)                              (engine-side only)
  4. fold accepted outcomes into calibration buffers + ACI          (online calibration)
  5. apply accepted prints to the state, refit the matrix           (state -> close t)
  6. every ``retrain_every`` days: train a new snapshot on a trailing
     window, split by time into proper-train / calibration          (atomic redeploy)

Running the service build and the backtest through this single code path means
the numbers in the benchmark report are produced by the code that serves.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..market.data import MarketData
from .config import EngineConfig
from .conformal import METHODS, PRIMARY_METHOD, IntervalMethod, MethodState
from .models import PointScaleModel, train_point_scale
from .state import CATEGORICAL, FEATURES, LIQ_BUCKETS, MarketState
from .universe import CurveBook, TradeObservations, Universe, day_ordinal

__all__ = ["ModelSnapshot", "PipelineResult", "StreamingPipeline", "train_snapshot"]


@dataclass(frozen=True)
class ModelSnapshot:
    version: str
    trained_through: np.datetime64
    trained_through_ord: int
    model: PointScaleModel
    methods: dict[str, MethodState]  # calibration state at training time
    n_train: int
    n_calib: int
    train_days: tuple[str, str]
    calib_days: tuple[str, str]
    fit_seconds: float
    feature_lo: np.ndarray  # training-domain envelope (nan-aware min/max per feature)
    feature_hi: np.ndarray
    categories: dict[str, frozenset[int]]


def train_snapshot(
    X: np.ndarray, y: np.ndarray, matrix: np.ndarray, groups: np.ndarray, ords: np.ndarray,
    day_idx: np.ndarray, days: np.ndarray, through: int, cfg: EngineConfig,
    methods: dict[str, IntervalMethod], prev_methods: dict[str, MethodState] | None = None,
) -> ModelSnapshot:
    """Fit point+scale on the earlier part of the window, calibrate on the latest part."""
    t0 = time.perf_counter()
    uniq = np.unique(day_idx)
    n_cal_days = max(1, int(math.ceil(cfg.calib_frac * uniq.shape[0])))
    cal_days = uniq[-n_cal_days:]
    is_cal = np.isin(day_idx, cal_days)
    tr = ~is_cal
    model = train_point_scale(X[tr], y[tr] - matrix[tr], ords[tr], cfg)
    yhat, sigma = model.predict(X[is_cal], matrix[is_cal])
    resid = y[is_cal] - yhat
    states = {}
    for name, method in methods.items():
        ms = MethodState.initial(method, cfg.levels, resid, sigma, groups[is_cal],
                                 cfg.calib_capacity, cfg.min_group_size, n_groups=len(LIQ_BUCKETS))
        if prev_methods is not None and name in prev_methods and method.aci:
            ms = MethodState(ms.method, ms.levels, ms.buffer, prev_methods[name].alpha.copy())
        states[name] = ms
    Xtr = X[tr]
    with np.errstate(all="ignore"):
        f_lo = np.array([np.nanmin(c) if np.isfinite(c).any() else np.nan for c in Xtr.T])
        f_hi = np.array([np.nanmax(c) if np.isfinite(c).any() else np.nan for c in Xtr.T])
    cats = {f: frozenset(int(v) for v in np.unique(Xtr[:, FEATURES.index(f)])) for f in CATEGORICAL}
    digest = hashlib.sha1(np.ascontiguousarray(y).tobytes() + np.ascontiguousarray(X[:, :4]).tobytes()).hexdigest()[:8]
    d_str = str(days[through])
    return ModelSnapshot(
        version=f"{d_str}.{digest}", trained_through=days[through], trained_through_ord=int(ords.max()),
        model=model, methods=states, n_train=int(tr.sum()), n_calib=int(is_cal.sum()),
        train_days=(str(days[uniq[0]]), str(days[uniq[-n_cal_days - 1]] if uniq.shape[0] > n_cal_days else days[uniq[0]])),
        calib_days=(str(days[cal_days[0]]), str(days[cal_days[-1]])),
        fit_seconds=time.perf_counter() - t0,
        feature_lo=f_lo, feature_hi=f_hi, categories=cats,
    )


@dataclass
class PipelineResult:
    universe: Universe
    curves: CurveBook
    obs: TradeObservations
    state: MarketState
    snapshot: ModelSnapshot | None
    methods: dict[str, MethodState]
    cfg: EngineConfig
    # per-print records (aligned with obs)
    accepted: np.ndarray
    predicted: np.ndarray
    X: np.ndarray
    matrix: np.ndarray
    carry: np.ndarray
    liq_bucket: np.ndarray
    notch: np.ndarray
    yhat: np.ndarray
    sigma: np.ndarray
    lo: dict[str, np.ndarray]
    hi: dict[str, np.ndarray]
    pvalue: np.ndarray
    snapshot_id: np.ndarray
    # per-day series
    alpha_path: dict[str, np.ndarray]  # method -> (D, G, L) working alpha at start of day
    snapshots: list[ModelSnapshot] = field(default_factory=list)
    universe_valuations: dict | None = None
    timings: dict = field(default_factory=dict)

    @property
    def days(self) -> np.ndarray:
        return self.curves.days


class StreamingPipeline:
    def __init__(self, data: MarketData, cfg: EngineConfig = EngineConfig(), methods=None,
                 value_universe_daily: bool = False):
        self.data = data
        self.cfg = cfg
        chosen = list(methods) if methods is not None else list(METHODS)
        self.methods: dict[str, IntervalMethod] = {}
        for m in chosen:
            im = m if isinstance(m, IntervalMethod) else METHODS[m]
            self.methods[im.name] = im
        self.methods.setdefault(PRIMARY_METHOD, METHODS[PRIMARY_METHOD])
        self.method_names = list(self.methods)
        self.value_universe_daily = value_universe_daily

    def run(self) -> PipelineResult:
        cfg = self.cfg
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        uni = Universe(self.data)
        curves = CurveBook.fit(self.data)
        timings["curves"] = time.perf_counter() - t0
        t1 = time.perf_counter()
        obs = TradeObservations.compute(self.data, uni, curves)
        timings["observed_spreads"] = time.perf_counter() - t1
        days = curves.days
        D, N, L = days.shape[0], obs.day_idx.shape[0], len(cfg.levels)
        ords = day_ordinal(days, uni.calendar)
        notch_mat, action_mat = uni.notch_matrix(days)
        state = MarketState(uni.n_bonds, uni.n_issuers, cfg)

        F = len(FEATURES)
        rec_X = np.full((N, F), np.nan)
        rec = {k: np.full(N, np.nan) for k in ("matrix", "carry", "yhat", "sigma", "pvalue")}
        accepted = np.zeros(N, dtype=bool)
        predicted = np.zeros(N, dtype=bool)
        liq = np.zeros(N, dtype=np.int64)
        notch_rec = np.zeros(N, dtype=np.int64)
        snap_id = np.full(N, -1, dtype=np.int64)
        lo = {m: np.full((N, L), np.nan) for m in self.method_names}
        hi = {m: np.full((N, L), np.nan) for m in self.method_names}
        G = len(LIQ_BUCKETS)
        alpha_path = {m: np.full((D, G, L), np.nan) for m in self.method_names}
        bounds = np.searchsorted(obs.day_idx, np.arange(D + 1))
        snapshot: ModelSnapshot | None = None
        mstates: dict[str, MethodState] = {}
        snapshots: list[ModelSnapshot] = []
        uv = None
        if self.value_universe_daily:
            uv = {"yhat": np.full((uni.n_bonds, D), np.nan), "sigma": np.full((uni.n_bonds, D), np.nan),
                  "lo": np.full((uni.n_bonds, D, L), np.nan), "hi": np.full((uni.n_bonds, D, L), np.nan),
                  "matrix": np.full((uni.n_bonds, D), np.nan), "carry": np.full((uni.n_bonds, D), np.nan),
                  "liq": np.full((uni.n_bonds, D), -1, dtype=np.int64)}
        all_bonds = np.arange(uni.n_bonds)
        t_loop = time.perf_counter()
        t_train = 0.0
        for d in range(D):
            for m, ms in mstates.items():
                alpha_path[m][d] = ms.alpha  # broadcasts (1, L) for non-Mondrian methods
            if uv is not None and snapshot is not None:
                alive = uni.bond_maturity > days[d]
                bidx = all_bonds[alive]
                st_u = uni.static_rows(bidx, np.full(bidx.shape[0], days[d]), notch_mat[uni.bond_issuer[bidx], d])
                fb_u = state.features(st_u, int(ords[d]), action_mat[uni.bond_issuer[bidx], d])
                yh, sg = snapshot.model.predict(fb_u.X, fb_u.matrix)
                iv = mstates[PRIMARY_METHOD].intervals(yh, sg, fb_u.liq_bucket)
                uv["yhat"][bidx, d], uv["sigma"][bidx, d] = yh, sg
                uv["lo"][bidx, d], uv["hi"][bidx, d] = iv.lo, iv.hi
                uv["matrix"][bidx, d], uv["carry"][bidx, d] = fb_u.matrix, fb_u.carry
                uv["liq"][bidx, d] = fb_u.liq_bucket
            a, b = bounds[d], bounds[d + 1]
            idx = np.arange(a, b)
            bidx = obs.bond_idx[idx]
            iss = uni.bond_issuer[bidx]
            st = uni.static_rows(bidx, np.full(idx.shape[0], days[d]), notch_mat[iss, d])
            fb = state.features(st, int(ords[d]), action_mat[iss, d])
            y = obs.spread_bp[idx]
            acc = state.screen(st, fb, y, obs.solvable[idx], int(ords[d]))
            rec_X[idx] = fb.X
            rec["matrix"][idx], rec["carry"][idx] = fb.matrix, fb.carry
            liq[idx], notch_rec[idx], accepted[idx] = fb.liq_bucket, st.notch, acc
            if snapshot is not None and idx.shape[0]:
                yh, sg = snapshot.model.predict(fb.X, fb.matrix)
                rec["yhat"][idx], rec["sigma"][idx] = yh, sg
                predicted[idx] = True
                snap_id[idx] = len(snapshots) - 1
                prim = mstates[PRIMARY_METHOD]
                rec["pvalue"][idx] = prim.buffer.p_values(
                    prim.scores(y - yh, sg), fb.liq_bucket, prim.method.mondrian
                )
                for m, ms in mstates.items():
                    iv = ms.intervals(yh, sg, fb.liq_bucket)
                    lo[m][idx], hi[m][idx] = iv.lo, iv.hi
                    ka = np.flatnonzero(acc)
                    sub = type(iv)(iv.lo[ka], iv.hi[ka], iv.q[ka])
                    gamma = ms.method.gamma if ms.method.gamma is not None else cfg.aci_gamma
                    mstates[m] = ms.updated(y[ka] - yh[ka], sg[ka], fb.liq_bucket[ka], sub, y[ka], gamma)
            state.apply_day(st.take(np.flatnonzero(acc)), y[acc], obs.size_cr[idx][acc], int(ords[d]))

            if d >= cfg.warmup_days and (d - cfg.warmup_days) % cfg.retrain_every == 0:
                tt = time.perf_counter()
                lo_day = max(cfg.burn_in_days, d - cfg.train_window + 1)
                sel = accepted & (obs.day_idx >= lo_day) & (obs.day_idx <= d)
                snapshot = train_snapshot(
                    rec_X[sel], obs.spread_bp[sel], rec["matrix"][sel], liq[sel], ords[obs.day_idx[sel]],
                    obs.day_idx[sel], days, d, cfg, self.methods, mstates or None,
                )
                snapshots.append(snapshot)
                mstates = dict(snapshot.methods)
                t_train += time.perf_counter() - tt
        timings["stream_total"] = time.perf_counter() - t_loop
        timings["training"] = t_train
        timings["total"] = time.perf_counter() - t0
        return PipelineResult(
            universe=uni, curves=curves, obs=obs, state=state, snapshot=snapshot, methods=mstates, cfg=cfg,
            accepted=accepted, predicted=predicted, X=rec_X, matrix=rec["matrix"], carry=rec["carry"],
            liq_bucket=liq, notch=notch_rec, yhat=rec["yhat"], sigma=rec["sigma"], lo=lo, hi=hi,
            pvalue=rec["pvalue"], snapshot_id=snap_id, alpha_path=alpha_path, snapshots=snapshots,
            universe_valuations=uv, timings=timings,
        )


def records_frame(res: PipelineResult) -> pd.DataFrame:
    """Per-print records as a DataFrame (for reports and debugging)."""
    return pd.DataFrame({
        "trade_id": res.obs.trade_id, "day_idx": res.obs.day_idx, "bond_idx": res.obs.bond_idx,
        "y": res.obs.spread_bp, "accepted": res.accepted, "predicted": res.predicted,
        "yhat": res.yhat, "sigma": res.sigma, "matrix": res.matrix, "carry": res.carry,
        "liq_bucket": res.liq_bucket, "notch": res.notch,
    })
