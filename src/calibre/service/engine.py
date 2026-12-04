"""Concurrency-safe online valuation engine.

Concurrency model
-----------------
* All engine state lives in one immutable :class:`EngineState`. The service
  holds a single reference ``self._state``; publishing a new state is one
  reference assignment (atomic under the GIL). Readers take the reference once
  and compute entirely from it, so a valuation can never mix model version N
  with calibration state N+1 (*snapshot consistency*). Every response carries
  ``state_seq`` so this is auditable.
* Writers (trade ingestion, end-of-day close, retrain swap) are serialised by
  one lock and use copy-on-write: copy -> mutate the copy -> publish.
* Retraining is *single-flight*: at most one background fit; the heavy fit runs
  outside the lock on a frozen copy of the training rows; the swap re-scores
  any prints ingested meanwhile with the new model so none are lost from
  calibration.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from dataclasses import dataclass, field, replace

import numpy as np

from ..evaluation.prequential import prequential_report
from ..inference.config import EngineConfig
from ..inference.conformal import METHODS, PRIMARY_METHOD, IntervalSet, MethodState
from ..inference.pipeline import ModelSnapshot, StreamingPipeline, train_snapshot
from ..inference.state import (
    CATEGORICAL,
    FEATURES,
    LIQ_BUCKETS,
    N_CALIB_GROUPS,
    MarketState,
    calib_group_label,
)
from ..inference.universe import StaticRows, Universe, day_ordinal
from ..market.data import MarketData
from ..market.reference import NOTCH, RATINGS, SECTOR_CODE, SECTORS, SENIORITIES, SENIORITY_CODE
from ..pricing.analytics import price_bounds_from_spread, spread_from_clean, value_from_spread
from ..pricing.bond import Bond
from ..pricing.cashflows import build_batch
from ..pricing.kernels import yield_from_price

__all__ = ["ValuationService", "EngineState", "ServiceError", "TermSheet"]


class ServiceError(ValueError):
    """Client-side error (unknown bond, invalid term sheet, ...). Maps to HTTP 4xx."""

    def __init__(self, message: str, status: int = 422):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class TermSheet:
    """Hypothetical / new-issue bond to value (no trading history)."""

    issue_date: dt.date
    maturity_date: dt.date
    coupon: float
    freq: int
    day_count: str
    seniority: str
    issue_size_cr: float
    issuer_id: str | None = None
    sector: str | None = None
    rating: str | None = None
    amortization: tuple = ()


@dataclass(frozen=True)
class LiveRow:
    X: np.ndarray
    matrix: float
    y: float
    group: int
    ordinal: int


@dataclass(frozen=True)
class EngineState:
    seq: int
    snapshot: ModelSnapshot
    calib: MethodState  # live calibration of the production method
    market: MarketState  # treated as immutable once published
    as_of: np.datetime64  # valuation (trade) date
    curve_date: np.datetime64
    curve_params: np.ndarray
    live_rows: tuple[LiveRow, ...] = ()
    monitor: dict = field(default_factory=dict)
    # Per-state memo of universe-wide predictions. init=False is essential:
    # dataclasses.replace() then gives every new state a fresh, empty cache
    # instead of sharing (and serving) its predecessor's predictions.
    cache: dict = field(default_factory=dict, init=False, compare=False, repr=False)


def _dt(d) -> dt.date:
    return dt.date.fromisoformat(str(np.datetime64(d, "D")))


class ValuationService:
    MAX_BATCH = 2000

    def __init__(self, data: MarketData, cfg: EngineConfig | None = None, keep_history: bool = False):
        self.cfg = cfg = cfg or EngineConfig()
        self.data = data
        self._lock = threading.Lock()
        self._retrain_lock = threading.Lock()
        self._retrain_status: dict = {"state": "idle"}
        self._keep_history = keep_history
        self.history: dict[int, EngineState] = {}
        t0 = time.perf_counter()
        res = StreamingPipeline(data, cfg).run()
        if res.snapshot is None:
            raise ServiceError("not enough history to train a model (need > warmup_days of quotes)", 400)
        self.universe: Universe = res.universe
        self.curves = res.curves
        self.build_seconds = time.perf_counter() - t0
        self.pipeline_monitor = prequential_report(res)
        self._history_rows = _history_rows(res)
        self._meta = [self._static_meta(b) for b in range(self.universe.n_bonds)]
        last = res.days[-1]
        as_of = self.universe.calendar.add_business_days(last, 1)
        self._state = EngineState(
            seq=0, snapshot=res.snapshot, calib=res.methods[PRIMARY_METHOD], market=res.state,
            as_of=as_of, curve_date=last, curve_params=res.curves.params[-1],
            monitor=_empty_live_monitor(cfg.levels),
        )
        self._record(self._state)

    # ------------------------------------------------------------------ state access
    @property
    def state(self) -> EngineState:
        return self._state

    def _publish(self, new: EngineState) -> None:
        self._state = new
        self._record(new)

    def _record(self, st: EngineState) -> None:
        if self._keep_history:
            self.history[st.seq] = st

    # ------------------------------------------------------------------ helpers
    def _notch_and_action(self, issuer_idx: np.ndarray, as_of) -> tuple[np.ndarray, np.ndarray]:
        notch, last = self.universe.notch_asof(as_of)
        return notch[issuer_idx], last[issuer_idx]

    def _static_for_bonds(self, bidx: np.ndarray, st: EngineState) -> tuple[StaticRows, np.ndarray]:
        iss = self.universe.bond_issuer[bidx]
        notch, action = self._notch_and_action(iss, st.as_of)
        rows = self.universe.static_rows(bidx, np.full(bidx.shape[0], st.as_of), notch)
        return rows, action

    def bond_index(self, bond_ids: list[str]) -> np.ndarray:
        out = []
        for b in bond_ids:
            if b not in self.universe.bond_pos:
                raise ServiceError(f"unknown bond_id {b!r}", 404)
            out.append(self.universe.bond_pos[b])
        return np.asarray(out, dtype=np.int64)

    # ------------------------------------------------------------------ valuation core
    def _predict(self, st: EngineState, rows: StaticRows, action: np.ndarray):
        now = int(day_ordinal(st.as_of, self.universe.calendar))
        fb = st.market.features(rows, now, action)
        yhat, sigma = st.snapshot.model.predict(fb.X, fb.matrix)
        iv: IntervalSet = st.calib.intervals(yhat, sigma, fb.group)
        return fb, yhat, sigma, iv

    def _universe_predictions(self, st: EngineState) -> dict:
        """All live bonds' features, predictions and intervals for one state,
        computed once in a single vectorised pass and memoised on the immutable
        state (so it can never be stale). Concurrent first readers may both
        compute it; the result is deterministic, so the race is benign."""
        c = st.cache.get("universe")
        if c is None:
            alive = np.flatnonzero(self.universe.bond_maturity > st.as_of)
            rows, action = self._static_for_bonds(alive, st)
            fb, yhat, sigma, iv = self._predict(st, rows, action)
            pos = np.full(self.universe.n_bonds, -1, dtype=np.int64)
            pos[alive] = np.arange(alive.shape[0])
            c = {"alive": alive, "pos": pos, "rows": rows, "action": action, "fb": fb, "yhat": yhat,
                 "sigma": sigma, "iv": iv}
            st.cache["universe"] = c
        return c

    def _value_rows(self, st: EngineState, rows: StaticRows, action: np.ndarray, schedules, extra: list[dict],
                    want_cashflows: bool = False, pred=None) -> list[dict]:
        fb, yhat, sigma, iv = pred if pred is not None else self._predict(st, rows, action)
        settle = self.universe.calendar.add_business_days(np.full(rows.n, st.as_of), self.data.settlement_lag)
        cb = build_batch(schedules, settle)
        params = np.broadcast_to(st.curve_params, (rows.n, 6))
        val = value_from_spread(cb, params, yhat)
        L = len(self.cfg.levels)
        out = []
        lo_flat, hi_flat = iv.lo.reshape(-1), iv.hi.reshape(-1)
        rep = np.repeat(np.arange(rows.n), L)
        cb_rep = cb.take(rep)
        p_lo, p_hi = price_bounds_from_spread(cb_rep, np.broadcast_to(st.curve_params, (rep.shape[0], 6)), lo_flat, hi_flat)
        y_hi = yield_from_price(cb_rep, np.where(np.isfinite(p_lo), p_lo + cb_rep.accrued, np.nan)).value
        y_lo = yield_from_price(cb_rep, np.where(np.isfinite(p_hi), p_hi + cb_rep.accrued, np.nan)).value
        ood = self._ood(st.snapshot, fb.X)
        for i in range(rows.n):
            if not cb.valid[i]:
                raise ServiceError(f"{extra[i].get('bond_id', 'bond')} has no remaining cash flows at {settle[i]}", 422)
            group = int(fb.group[i])
            liq = int(fb.liq_bucket[i])
            ivs = []
            for j, lv in enumerate(self.cfg.levels):
                k = i * L + j
                ivs.append({
                    "level": lv,
                    "spread_bp": [_f(iv.lo[i, j]), _f(iv.hi[i, j])],
                    "clean_price": [_f(p_lo[k]), _f(p_hi[k])],
                    "ytm_pct": [_f(y_lo[k] * 100), _f(y_hi[k] * 100)],
                    "unbounded": bool(not (np.isfinite(iv.lo[i, j]) and np.isfinite(iv.hi[i, j]))),
                })
            x = fb.X[i]
            fx = dict(zip(FEATURES, x))
            item = {
                **extra[i],
                "as_of": str(st.as_of), "settlement": str(settle[i]), "curve_date": str(st.curve_date),
                "state_seq": st.seq, "model_version": st.snapshot.version,
                "point": {
                    "spread_bp": float(yhat[i]), "clean_price": float(val.clean[i]), "dirty_price": float(val.dirty[i]),
                    "accrued": float(val.accrued[i]), "ytm_pct": _f(val.ytm[i] * 100),
                    "modified_duration": _f(val.modified_duration[i]), "convexity": _f(val.convexity[i]),
                    "dv01": _f(val.dv01[i]), "cs01": _f(val.cs01[i]), "spread_duration": _f(val.spread_duration[i]),
                },
                "intervals": ivs,
                "uncertainty": {
                    "sigma_bp": float(sigma[i]), "method": PRIMARY_METHOD,
                    "calibration_group": calib_group_label(group),
                    "group_scores": st.calib.buffer.n(group), "pooled_scores": st.calib.buffer.n(),
                    "working_alpha": {f"{lv:g}": float(a) for lv, a in
                                      zip(self.cfg.levels, st.calib.alpha[st.calib.aci_group(np.array([group]))[0]])},
                },
                "decomposition": {
                    "matrix_bp": float(fb.matrix[i]),
                    "model_adjustment_bp": float(yhat[i] - fb.matrix[i]),
                    "carry_forward_bp": float(fb.carry[i]),
                },
                "diagnostics": {
                    "liquidity_bucket": LIQ_BUCKETS[liq],
                    "days_since_last_print": _f(fx["age"]),
                    "last_print_residual_bp": _f(fx["carry_resid"]),
                    "issuer_peer_effect_bp": _f(fx["peer_resid"]),
                    "issuer_peer_weight": float(fx["peer_weight"]),
                    "decayed_print_count": float(fx["trade_count"]),
                    "notch_change_since_last_print": _f(fx["notch_change"]),
                    "out_of_domain": ood[i],
                },
            }
            if want_cashflows:
                m = cb.mask[i]
                pay = _future_pay_dates(schedules[i], settle[i])
                item["cashflows"] = [{"date": str(d), "amount": float(a), "time_years": float(t)}
                                     for d, a, t in zip(pay, cb.amounts[i][m], cb.times[i][m])]
            out.append(item)
        return out

    @staticmethod
    def _ood(snap: ModelSnapshot, X: np.ndarray) -> list[list[str]]:
        """Applicability-domain flags: inputs outside the training envelope.

        Conformal coverage is *marginal*; a bond far outside the training
        support is still covered on average but deserves a visible warning.
        Vectorised: one boolean mask per rule, then a single pass to label.
        """
        checks: list[tuple[str, np.ndarray]] = []
        for f in CATEGORICAL:
            col = X[:, FEATURES.index(f)].astype(np.int64)
            checks.append((f"{f} not seen in training", ~np.isin(col, list(snap.categories[f]))))
        for f in ("notch", "log1p_ttm", "log_size", "coupon"):
            j = FEATURES.index(f)
            lo, hi = snap.feature_lo[j], snap.feature_hi[j]
            if np.isfinite(lo):
                with np.errstate(invalid="ignore"):
                    checks.append((f"{f} outside training range", (X[:, j] < lo) | (X[:, j] > hi)))
        checks.append(("no trading history for bond or issuer",
                       ~np.isfinite(X[:, FEATURES.index("age")]) & ~np.isfinite(X[:, FEATURES.index("peer_resid")])))
        flagged = np.flatnonzero(np.any(np.column_stack([m for _, m in checks]), axis=1))
        res: list[list[str]] = [[] for _ in range(X.shape[0])]
        for i in flagged:
            res[i] = [msg for msg, m in checks if m[i]]
        return res

    # ------------------------------------------------------------------ public API
    def value_bonds(self, bond_ids: list[str], cashflows: bool = False) -> list[dict]:
        if not bond_ids:
            return []
        if len(bond_ids) > self.MAX_BATCH:
            raise ServiceError(f"batch too large: {len(bond_ids)} > {self.MAX_BATCH}", 413)
        return self._value_with_state(self._state, bond_ids, cashflows)  # single atomic read

    def _value_with_state(self, st: EngineState, bond_ids: list[str], cashflows: bool = False,
                          use_cache: bool = True) -> list[dict]:
        bidx = self.bond_index(bond_ids)
        notch, _ = self.universe.notch_asof(st.as_of)
        extra = [self._bond_meta(b, notch) for b in bidx]
        scheds = [self.universe.schedules[b] for b in bidx]
        if use_cache:
            u = self._universe_predictions(st)
            k = u["pos"][bidx]
            if (k >= 0).all():  # every requested bond is live: serve from the state's memo
                pred = (u["fb"].take(k), u["yhat"][k], u["sigma"][k], u["iv"].take(k))
                return self._value_rows(st, u["rows"].take(k), u["action"][k], scheds, extra, cashflows, pred)
        rows, action = self._static_for_bonds(bidx, st)
        return self._value_rows(st, rows, action, scheds, extra, cashflows)

    def value_term_sheet(self, ts: TermSheet) -> dict:
        st = self._state
        if ts.seniority not in SENIORITIES:
            raise ServiceError(f"seniority must be one of {SENIORITIES}")
        if ts.issue_size_cr <= 0 or not np.isfinite(ts.issue_size_cr):
            raise ServiceError("issue_size_cr must be positive")
        iss_idx = -1
        if ts.issuer_id is not None:
            if ts.issuer_id not in self.universe.issuer_pos:
                raise ServiceError(f"unknown issuer_id {ts.issuer_id!r}", 404)
            iss_idx = self.universe.issuer_pos[ts.issuer_id]
            sector = SECTORS[self.universe.issuer_sector[iss_idx]]
            notch, action = self._notch_and_action(np.array([iss_idx]), st.as_of)
            notch_v, action_v = int(notch[0]), int(action[0])
            if ts.rating is not None:
                notch_v = NOTCH[ts.rating]
        else:
            if ts.sector not in SECTOR_CODE or ts.rating not in NOTCH:
                raise ServiceError("sector and rating are required when issuer_id is not given")
            sector, notch_v, action_v = ts.sector, NOTCH[ts.rating], -1
        try:
            bond = Bond("TERMSHEET", ts.issue_date, ts.maturity_date, ts.coupon, ts.freq, ts.day_count,
                        amortization=tuple(ts.amortization), calendar=self.universe.calendar)
        except ValueError as e:
            raise ServiceError(f"invalid term sheet: {e}") from e
        ttm = (np.datetime64(ts.maturity_date) - st.as_of).astype(np.int64) / 365.25
        if ttm <= 0:
            raise ServiceError("maturity_date must be after the valuation date")
        rows = StaticRows(
            bond_idx=np.array([-1]), issuer_idx=np.array([iss_idx]), sector=np.array([SECTOR_CODE[sector]]),
            seniority=np.array([SENIORITY_CODE[ts.seniority]]), notch=np.array([notch_v]),
            ttm=np.array([max(ttm, 1 / 365.25)]), log_size=np.array([np.log(ts.issue_size_cr)]),
            coupon=np.array([ts.coupon]),
        )
        meta = {"bond_id": None, "issuer_id": ts.issuer_id, "sector": sector, "rating": RATINGS[notch_v - 1],
                "seniority": ts.seniority, "coupon": ts.coupon, "freq": ts.freq, "day_count": ts.day_count,
                "maturity_date": ts.maturity_date.isoformat(), "issue_size_cr": ts.issue_size_cr}
        return self._value_rows(st, rows, np.array([action_v]), [bond.schedule], [meta], want_cashflows=True)[0]

    def _static_meta(self, b: int) -> dict:
        r = self.data.bonds.iloc[b]
        iss = self.universe.bond_issuer[b]
        return {"bond_id": r["bond_id"], "issuer_id": r["issuer_id"], "issuer_name": self.universe.issuer_name[r["issuer_id"]],
                "sector": SECTORS[self.universe.issuer_sector[iss]], "seniority": r["seniority"],
                "coupon": float(r["coupon"]), "freq": int(r["freq"]), "day_count": r["day_count"],
                "maturity_date": str(r["maturity_date"]), "issue_size_cr": float(r["issue_size_cr"]),
                "amortizing": bool(str(r["amortization"]).strip())}

    def _bond_meta(self, b: int, issuer_notch: np.ndarray) -> dict:
        iss = self.universe.bond_issuer[b]
        return {**self._meta[b], "rating": RATINGS[issuer_notch[iss] - 1]}

    def universe_summary(self) -> list[dict]:
        """Every live bond with its point estimate and 90% interval (one consistent state)."""
        st = self._state
        u = self._universe_predictions(st)
        alive, rows, fb, yhat, iv = u["alive"], u["rows"], u["fb"], u["yhat"], u["iv"]
        j = self.cfg.levels.index(0.9) if 0.9 in self.cfg.levels else 0
        notch, _ = self.universe.notch_asof(st.as_of)
        out = []
        for k, b in enumerate(alive):
            iss = self.universe.bond_issuer[b]
            out.append({
                "bond_id": self.universe.bond_ids[b], "issuer_id": self.universe.issuer_ids[iss],
                "sector": SECTORS[self.universe.issuer_sector[iss]], "rating": RATINGS[notch[iss] - 1],
                "ttm_years": round(float(rows.ttm[k]), 3), "coupon": float(self.universe.bond_coupon[b]),
                "spread_bp": round(float(yhat[k]), 2), "lo90_bp": _f(iv.lo[k, j]), "hi90_bp": _f(iv.hi[k, j]),
                "liquidity": LIQ_BUCKETS[int(fb.liq_bucket[k])], "days_since_last_print": _f(fb.age[k]),
            })
        return out

    # ------------------------------------------------------------------ writes
    def ingest_trades(self, trades: list[dict]) -> list[dict]:
        """Prequential ingestion: score each print against the *current* interval,
        then (if accepted by the filter) fold it into state and calibration."""
        if len(trades) > self.MAX_BATCH:
            raise ServiceError(f"batch too large: {len(trades)} > {self.MAX_BATCH}", 413)
        results = []
        with self._lock:
            st = self._state
            market = st.market.copy()
            calib, live, monitor = st.calib, list(st.live_rows), _copy_monitor(st.monitor)
            now = int(day_ordinal(st.as_of, self.universe.calendar))
            for t in trades:
                bidx = self.bond_index([t["bond_id"]])
                price = float(t["clean_price"])
                size = float(t.get("size_cr", 5.0))
                if not np.isfinite(price) or price <= 0 or not np.isfinite(size) or size <= 0:
                    raise ServiceError("clean_price and size_cr must be positive finite numbers")
                rows, action = self._static_for_bonds(bidx, st)
                settle = self.universe.calendar.add_business_days(np.array([st.as_of]), self.data.settlement_lag)
                cb = build_batch([self.universe.schedules[bidx[0]]], settle)
                if not cb.valid[0]:
                    raise ServiceError(f"{t['bond_id']} has matured", 422)
                y, ok = spread_from_clean(cb, st.curve_params[None, :], np.array([price]))
                fb = market.features(rows, now, action)
                yhat, sigma = st.snapshot.model.predict(fb.X, fb.matrix)
                iv = calib.intervals(yhat, sigma, fb.group)
                accepted = bool(market.screen(rows, fb, y, ok, now)[0])
                covered = [bool(ok[0] and iv.lo[0, j] <= y[0] <= iv.hi[0, j]) for j in range(len(self.cfg.levels))]
                if accepted:
                    calib = calib.updated(y - yhat, sigma, fb.group, iv, y, self.cfg.aci_gamma)
                    market.apply_day(rows, y, np.array([size]), now, refit=False)
                    live.append(LiveRow(fb.X[0].copy(), float(fb.matrix[0]), float(y[0]), int(fb.group[0]), now))
                    _monitor_add(monitor, int(fb.liq_bucket[0]), covered)
                results.append({
                    "bond_id": t["bond_id"], "clean_price": price, "observed_spread_bp": _f(y[0]),
                    "predicted_spread_bp": float(yhat[0]), "accepted": accepted,
                    "covered": {f"{lv:g}": c for lv, c in zip(self.cfg.levels, covered)},
                    "interval_90_bp": [_f(iv.lo[0, self._j90]), _f(iv.hi[0, self._j90])],
                    "liquidity_bucket": LIQ_BUCKETS[int(fb.liq_bucket[0])],
                })
            new = replace(st, seq=st.seq + 1, calib=calib, market=market, live_rows=tuple(live), monitor=monitor)
            self._publish(new)
        for r in results:
            r["state_seq"] = new.seq
        return results

    @property
    def _j90(self) -> int:
        return self.cfg.levels.index(0.9) if 0.9 in self.cfg.levels else len(self.cfg.levels) // 2

    def close_day(self) -> dict:
        """End of day: refit the matrix on the window incl. today's prints, advance the date."""
        with self._lock:
            st = self._state
            market = st.market.copy()
            now = int(day_ordinal(st.as_of, self.universe.calendar))
            empty = StaticRows(*(np.zeros(0, dtype=np.int64) if f not in ("ttm", "log_size", "coupon") else np.zeros(0)
                                 for f in StaticRows.__dataclass_fields__))
            market.apply_day(empty, np.zeros(0), np.zeros(0), now, refit=True)
            nxt = self.universe.calendar.add_business_days(st.as_of, 1)
            new = replace(st, seq=st.seq + 1, market=market, as_of=nxt)
            self._publish(new)
        return {"closed": str(st.as_of), "as_of": str(nxt), "state_seq": new.seq}

    def retrain(self, block: bool = False) -> dict:
        """Single-flight retrain on history + live prints; atomic swap on completion."""
        if not self._retrain_lock.acquire(blocking=False):
            return {"started": False, **self._retrain_status}
        self._retrain_status = {"state": "running", "started_at": time.time()}

        def run():
            try:
                st0 = self._state
                cutoff = len(st0.live_rows)
                X, y, mat, grp, ords, day_idx, day_axis = self._training_rows(st0, cutoff)
                snap = train_snapshot(X, y, mat, grp, ords, day_idx, day_axis, int(day_idx.max()), self.cfg,
                                      {PRIMARY_METHOD: METHODS[PRIMARY_METHOD]}, {PRIMARY_METHOD: st0.calib})
                with self._lock:
                    cur = self._state
                    calib = snap.methods[PRIMARY_METHOD]
                    late = cur.live_rows[cutoff:]  # prints ingested while we were fitting
                    if late:
                        Xl = np.stack([r.X for r in late])
                        ml = np.array([r.matrix for r in late])
                        yl = np.array([r.y for r in late])
                        gl = np.array([r.group for r in late])
                        yh, sg = snap.model.predict(Xl, ml)
                        calib = replace(calib, buffer=calib.buffer.appended(calib.scores(yl - yh, sg), gl))
                    new = replace(cur, seq=cur.seq + 1, snapshot=snap, calib=calib)
                    self._publish(new)
                self._retrain_status = {"state": "idle", "last_version": snap.version, "n_train": snap.n_train,
                                        "n_calib": snap.n_calib, "rescored_late_prints": len(late),
                                        "fit_seconds": round(snap.fit_seconds, 3), "state_seq": new.seq}
            except Exception as e:  # surfaced through /model; never kills the server
                self._retrain_status = {"state": "failed", "error": repr(e)}
            finally:
                self._retrain_lock.release()

        th = threading.Thread(target=run, name="calibre-retrain", daemon=True)
        th.start()
        if block:
            th.join()
        return {"started": True, **self._retrain_status}

    @property
    def retrain_status(self) -> dict:
        return dict(self._retrain_status)

    def _training_rows(self, st: EngineState, cutoff: int):
        h = self._history_rows
        live = st.live_rows[:cutoff]
        last_day = int(h["day_idx"].max())
        win_lo = last_day - self.cfg.train_window + 1
        keep = h["day_idx"] >= max(win_lo, self.cfg.burn_in_days)
        X = h["X"][keep]
        y = h["y"][keep]
        mat = h["matrix"][keep]
        grp = h["group"][keep]
        ords = h["ord"][keep]
        day_idx = h["day_idx"][keep]
        day_axis = self.curves.days
        if live:
            # live prints are the newest day(s); they land in the calibration split
            X = np.vstack([X, np.stack([r.X for r in live])])
            y = np.concatenate([y, [r.y for r in live]])
            mat = np.concatenate([mat, [r.matrix for r in live]])
            grp = np.concatenate([grp, [r.group for r in live]])
            lo = np.array([r.ordinal for r in live])
            ords = np.concatenate([ords, lo])
            live_ords = np.unique(lo)
            day_idx = np.concatenate([day_idx, last_day + 1 + np.searchsorted(live_ords, lo)])
            first_ord = int(day_ordinal(day_axis[0], self.universe.calendar))
            live_dates = self.universe.calendar.add_business_days(day_axis[0], live_ords - first_ord)
            day_axis = np.concatenate([day_axis[: last_day + 1], live_dates])
        return X, y, mat, grp, ords, day_idx, day_axis

    # ------------------------------------------------------------------ monitoring
    def model_info(self) -> dict:
        st = self._state
        s = st.snapshot
        return {
            "state_seq": st.seq, "as_of": str(st.as_of), "curve_date": str(st.curve_date),
            "model_version": s.version, "trained_through": str(s.trained_through),
            "n_train": s.n_train, "n_calib": s.n_calib, "train_days": list(s.train_days),
            "calib_days": list(s.calib_days), "oof_mae_bp": round(s.model.oof_mae, 3),
            "levels": list(self.cfg.levels), "method": METHODS[PRIMARY_METHOD].description,
            "calibration_scores": {"pooled": st.calib.buffer.n(),
                                   **{calib_group_label(g): st.calib.buffer.n(g) for g in range(N_CALIB_GROUPS)}},
            "working_alpha": {calib_group_label(g): {f"{lv:g}": round(float(a), 5)
                                                     for lv, a in zip(self.cfg.levels, st.calib.alpha[g])}
                              for g in range(N_CALIB_GROUPS)},
            "live_prints_ingested": len(st.live_rows), "retrain": self.retrain_status,
            "build_seconds": round(self.build_seconds, 2), "data_source": self.data.source,
            "universe": {"bonds": self.universe.n_bonds, "issuers": self.universe.n_issuers,
                         "prints": int(len(self.data.trades)), "days": int(self.curves.days.shape[0])},
        }

    def monitoring(self) -> dict:
        st = self._state
        return {"backtest_prequential": self.pipeline_monitor, "live": _monitor_view(st.monitor, self.cfg.levels)}

    def curve(self) -> dict:
        st = self._state
        from ..pricing.curve import nss_zero

        grid = np.round(np.concatenate([np.linspace(0.1, 2, 12), np.linspace(2.5, 30, 40)]), 4)
        z = nss_zero(grid, st.curve_params)
        bench = self.data.benchmark_bonds()
        q = self.data.gsec_quotes
        qd = q[q["date"] == _dt(st.curve_date)]
        pts = []
        if len(qd):
            settle = self.data.settle(np.full(len(qd), st.curve_date))
            cb = build_batch([bench[b].schedule for b in qd["bond_id"]], settle)
            ytm = yield_from_price(cb, qd["clean_price"].to_numpy() + cb.accrued).value
            for b, t, yv, alive in zip(qd["bond_id"], cb.times.max(axis=1), ytm, cb.valid):
                if alive and np.isfinite(yv):  # matured benchmarks carry no information
                    pts.append({"bond_id": b, "maturity_years": float(t), "ytm_pct": float(yv * 100)})
        idx = self.curves.index(st.curve_date)
        return {"curve_date": str(st.curve_date), "model": "Nelson-Siegel-Svensson (continuous compounding)",
                "params": dict(zip(["beta0", "beta1", "beta2", "beta3", "tau1", "tau2"], map(float, st.curve_params))),
                "fit_rmse_bp": float(self.curves.rmse_bp[idx]),
                "zero_curve": [{"t": float(t), "zero_pct": float(r * 100)} for t, r in zip(grid, z)],
                "benchmarks": pts}


# ---------------------------------------------------------------------- helpers


def _f(x) -> float | None:
    x = float(x)
    return x if np.isfinite(x) else None


def _future_pay_dates(sch, settle) -> np.ndarray:
    return sch.pay[sch.pay > settle]


def _history_rows(res) -> dict:
    m = res.accepted & np.isfinite(res.obs.spread_bp)
    cal = res.universe.calendar
    return {"X": res.X[m], "y": res.obs.spread_bp[m], "matrix": res.matrix[m], "group": res.group[m],
            "ord": day_ordinal(res.days[res.obs.day_idx[m]], cal), "day_idx": res.obs.day_idx[m]}


def _empty_live_monitor(levels) -> dict:
    return {"n": [0, 0, 0], "hits": [[0] * len(levels) for _ in range(3)]}


def _copy_monitor(m: dict) -> dict:
    return {"n": list(m["n"]), "hits": [list(h) for h in m["hits"]]}


def _monitor_add(m: dict, group: int, covered: list[bool]) -> None:
    m["n"][group] += 1
    for j, c in enumerate(covered):
        m["hits"][group][j] += int(c)


def _monitor_view(m: dict, levels) -> dict:
    tot = sum(m["n"])
    return {
        "n": tot,
        "coverage": [round(sum(h[j] for h in m["hits"]) / tot, 4) if tot else None for j in range(len(levels))],
        "by_liquidity": {LIQ_BUCKETS[g]: {"n": m["n"][g], "coverage": [round(h / m["n"][g], 4) if m["n"][g] else None
                                                                      for h in m["hits"][g]]} for g in range(3)},
    }
