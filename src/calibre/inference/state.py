"""As-of market state: the only memory the engine carries between days.

Leakage contract (tested in ``tests/invariants/test_no_lookahead.py``): features
for any valuation at business day ``t`` are a function of prints on days
``< t`` plus public static data (term sheets, ratings effective by ``t``).
:meth:`MarketState.features` never reads the day being predicted; the day's
prints enter only through :meth:`MarketState.apply_day` *after* prediction.

All per-bond / per-issuer accumulators are exponentially decayed in business
days, stored lazily as (value, last-update-ordinal) pairs.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from ..market.reference import N_NOTCHES, SECTORS
from .config import EngineConfig
from .matrix import MATRIX_DIM, fit_matrix, matrix_design, matrix_level
from .universe import StaticRows

__all__ = ["FEATURES", "CATEGORICAL", "MarketState", "FeatureBlock", "LIQ_BUCKETS", "band_of_notch"]

FEATURES = (
    "notch", "sector", "seniority", "log1p_ttm", "coupon", "log_size", "matrix",
    "carry_resid", "age", "notch_change", "peer_resid", "peer_weight", "trade_count",
    "days_since_rating_action",
)
CATEGORICAL = ("sector", "seniority")
LIQ_BUCKETS = ("liquid", "semi", "illiquid")
_BAND_EDGES = np.array([2, 4, 7, N_NOTCHES])  # AAA/AA+ | AA/AA- | A | BBB
BAND_LABELS = ("AAA/AA+", "AA/AA-", "A", "BBB")

# Calibration cells: rating band x liquidity bucket, with the rating band as the
# parent group (hierarchical Mondrian: cell -> band -> pooled).
N_CALIB_GROUPS = len(BAND_LABELS) * len(LIQ_BUCKETS)
_PARENT_BASE = 1000
CALIB_PARENTS = tuple((g, _PARENT_BASE + g // len(LIQ_BUCKETS)) for g in range(N_CALIB_GROUPS))


def band_of_notch(notch: np.ndarray) -> np.ndarray:
    return np.searchsorted(_BAND_EDGES, np.asarray(notch), side="left")


def calib_group(notch: np.ndarray, liq_bucket: np.ndarray) -> np.ndarray:
    return band_of_notch(notch) * len(LIQ_BUCKETS) + np.asarray(liq_bucket)


def calib_group_label(g: int) -> str:
    return f"{BAND_LABELS[g // len(LIQ_BUCKETS)]} / {LIQ_BUCKETS[g % len(LIQ_BUCKETS)]}"


@dataclass(frozen=True)
class FeatureBlock:
    X: np.ndarray  # (n, len(FEATURES))
    matrix: np.ndarray  # matrix-baseline spread (bp)
    carry: np.ndarray  # classic "last print + market move" estimate (bp)
    liq_bucket: np.ndarray  # index into LIQ_BUCKETS
    age: np.ndarray
    group: np.ndarray  # calibration cell (rating band x liquidity)

    def take(self, idx) -> "FeatureBlock":
        return FeatureBlock(self.X[idx], self.matrix[idx], self.carry[idx], self.liq_bucket[idx], self.age[idx],
                            self.group[idx])


def _decay(val, day, now, hl):
    return val * np.power(0.5, np.maximum(now - day, 0) / hl)


class MarketState:
    """Mutable during the streaming build; copied (copy-on-write) by the service."""

    def __init__(self, n_bonds: int, n_issuers: int, cfg: EngineConfig):
        self.cfg = cfg
        self.theta = np.zeros(MATRIX_DIM)
        self.theta_ord = -1  # ordinal of the last matrix fit
        self.n_matrix_fits = 0
        nb, ni = n_bonds, n_issuers
        self.b_last_resid = np.full(nb, np.nan)
        self.b_last_ord = np.full(nb, -1, dtype=np.int64)
        self.b_last_notch = np.zeros(nb, dtype=np.int64)
        self.b_cnt = np.zeros(nb)
        self.b_cnt_ord = np.zeros(nb, dtype=np.int64)
        self.b_w = np.zeros(nb)
        self.b_wr = np.zeros(nb)
        self.b_s_ord = np.zeros(nb, dtype=np.int64)
        self.i_w = np.zeros(ni)
        self.i_wr = np.zeros(ni)
        self.i_s_ord = np.zeros(ni, dtype=np.int64)
        self.b_pend_y = np.full(nb, np.nan)  # last rejected print awaiting confirmation
        self.b_pend_ord = np.full(nb, -1, dtype=np.int64)
        # robust residual scale per rating band, for the print filter
        self.band_scale = np.array([12.0, 16.0, 22.0, 32.0])
        # trailing matrix-fit buffer: list of (ordinal, design, y, weight)
        self._buf: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

    def copy(self) -> "MarketState":
        new = copy.copy(self)
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray):
                setattr(new, k, v.copy())
        new._buf = list(self._buf)  # tuples of immutable-by-convention arrays
        return new

    # ------------------------------------------------------------------ features
    def features(self, st: StaticRows, now: int, rating_action_ord: np.ndarray) -> FeatureBlock:
        """Feature rows for valuation at business-day ordinal ``now``.

        ``rating_action_ord``: per-row ordinal of the issuer's latest rating
        action effective by ``now`` (-1 if none).
        """
        cfg = self.cfg
        design = matrix_design(st)
        matrix = matrix_level(design, self.theta)
        b = st.bond_idx
        known = b >= 0
        bi = np.where(known, b, 0)
        last = np.where(known, self.b_last_ord[bi], -1)
        has = last >= 0
        age = np.where(has, now - last, np.nan).astype(np.float64)
        carry_resid = np.where(has, self.b_last_resid[bi], np.nan)
        notch_change = np.where(has, st.notch - self.b_last_notch[bi], np.nan).astype(np.float64)
        cnt = np.where(known, _decay(self.b_cnt[bi], self.b_cnt_ord[bi], now, cfg.count_halflife), 0.0)

        ii = st.issuer_idx
        iknown = ii >= 0
        iii = np.where(iknown, ii, 0)
        iw = np.where(iknown, _decay(self.i_w[iii], self.i_s_ord[iii], now, cfg.issuer_halflife), 0.0)
        iwr = np.where(iknown, _decay(self.i_wr[iii], self.i_s_ord[iii], now, cfg.issuer_halflife), 0.0)
        bw = np.where(known, _decay(self.b_w[bi], self.b_s_ord[bi], now, cfg.issuer_halflife), 0.0)
        bwr = np.where(known, _decay(self.b_wr[bi], self.b_s_ord[bi], now, cfg.issuer_halflife), 0.0)
        pw = np.maximum(iw - bw, 0.0)  # peers = issuer's other bonds (leave-own-bond-out)
        pwr = iwr - bwr
        peer = np.where(pw > 0.05, pwr / (pw + cfg.peer_shrinkage), np.nan)

        dsra = np.where(rating_action_ord >= 0, now - rating_action_ord, np.nan).astype(np.float64)
        X = np.column_stack([
            st.notch.astype(np.float64), st.sector.astype(np.float64), st.seniority.astype(np.float64),
            np.log1p(st.ttm), st.coupon * 100.0, st.log_size, matrix, carry_resid, age, notch_change,
            peer, pw, cnt, dsra,
        ])
        carry = matrix + np.where(has, carry_resid, np.where(np.isfinite(peer), peer, 0.0))
        liq = np.where(~has, 2, np.where(age <= cfg.liquid_max_age, 0, np.where(age <= cfg.semi_max_age, 1, 2)))
        liq = liq.astype(np.int64)
        return FeatureBlock(X=X, matrix=matrix, carry=carry, liq_bucket=liq, age=age,
                            group=calib_group(st.notch, liq))

    # ------------------------------------------------------------------ print filter
    def screen(self, st: StaticRows, fb: FeatureBlock, y: np.ndarray, solvable: np.ndarray, now: int) -> np.ndarray:
        """Return a boolean *accept* mask for same-day prints.

        1. Unsolvable prints (price outside the attainable range) are rejected.
        2. Before the first matrix fit there is no prior expectation: accept.
        3. Residual to the prior expectation, net of today's *market move*
           estimated hierarchically from the other prints ((sector, band), then
           sector), is compared with ``k * band_scale * sqrt(1 + age / tau)``
           (floored): a stale expectation is allowed proportionally more error,
           as the variance of a random walk grows linearly with time.
        4. Confirmation: a rejected print is accepted if another independent
           print of the same bond agrees with it (same day, or a pending rejected
           print within ``clean_confirm_days``). This breaks the death spiral in
           which a re-priced bond is rejected forever because rejected prints
           never update its state - real markets confirm, fat fingers do not.
        """
        cfg = self.cfg
        accept = solvable & np.isfinite(y)
        if self.n_matrix_fits == 0 or st.n == 0:
            return accept
        r = np.where(accept, y - fb.carry, np.nan)
        band = band_of_notch(st.notch)
        move = np.zeros(st.n)
        for k in range(len(SECTORS)):
            sec = (st.sector == k) & accept
            if sec.sum() < cfg.clean_min_sector_prints:
                continue
            move[sec] = np.median(r[sec])
            for bb in range(len(self.band_scale)):
                cell = sec & (band == bb)
                if cell.sum() >= cfg.clean_min_sector_prints:
                    move[cell] = np.median(r[cell])
        adj = np.abs(r - move)
        stale = np.where(np.isfinite(fb.age), fb.age, cfg.clean_never_age)
        scale = self.band_scale[band]
        thresh = np.maximum(cfg.clean_k * scale * np.sqrt(1.0 + stale / cfg.clean_stale_tau), cfg.clean_floor_bp)
        with np.errstate(invalid="ignore"):
            ok = accept & (adj <= thresh)
        tol = np.maximum(cfg.clean_confirm_bp, 2.0 * scale)
        b = st.bond_idx
        known = b >= 0
        bi = np.where(known, b, 0)
        cand = accept & ~ok & known
        confirmed = np.zeros(st.n, dtype=bool)
        pend_ord = self.b_pend_ord[bi]
        prior_ok = cand & (pend_ord >= 0) & (now - pend_ord <= cfg.clean_confirm_days)
        confirmed |= prior_ok & (np.abs(y - self.b_pend_y[bi]) <= tol)
        for bond in np.unique(b[cand]):  # same-day agreement between independent prints
            rows = np.flatnonzero(cand & (b == bond))
            if rows.shape[0] >= 2 and np.ptp(y[rows]) <= tol[rows].min():
                confirmed[rows] = True
        final = ok | confirmed
        rej = cand & ~confirmed
        self.b_pend_y[b[rej]] = y[rej]
        self.b_pend_ord[b[rej]] = now
        self.b_pend_ord[b[final & known]] = -1
        for k in range(len(self.band_scale)):  # robust scale tracks only unconfirmed-clean prints
            m = ok & (band == k)
            if m.any():
                self.band_scale[k] = (1 - cfg.clean_scale_alpha) * self.band_scale[k] + cfg.clean_scale_alpha * float(
                    np.median(adj[m])
                ) * 1.2533
        return final

    # ------------------------------------------------------------------ updates
    def apply_day(
        self, st: StaticRows, y: np.ndarray, size_cr: np.ndarray, now: int, refit: bool = True
    ) -> None:
        """Incorporate *accepted* prints observed at ordinal ``now``.

        With ``refit`` the matrix is re-estimated first, so stored residuals are
        relative to the same-day market level.
        """
        cfg = self.cfg
        if st.n:
            design = matrix_design(st)
            w = np.where(size_cr < cfg.retail_size_cr, cfg.retail_weight, 1.0)
            self._buf.append((now, design, y.astype(np.float64), w))
        self._buf = [e for e in self._buf if now - e[0] < cfg.matrix_window]
        if refit and self._buf:
            Xs = np.concatenate([e[1] for e in self._buf])
            ys = np.concatenate([e[2] for e in self._buf])
            ws = np.concatenate([e[3] * 0.5 ** ((now - e[0]) / cfg.matrix_halflife) for e in self._buf])
            self.theta = fit_matrix(Xs, ys, ws, self.theta, cfg.matrix_lam_prior, cfg.matrix_lam_smooth)
            self.theta_ord = now
            self.n_matrix_fits += 1
        if not st.n:
            return
        resid = y - matrix_level(matrix_design(st), self.theta)
        # aggregate to one observation per bond for the carry / peer statistics
        bonds, inv = np.unique(st.bond_idx, return_inverse=True)
        cnt = np.bincount(inv).astype(np.float64)
        r_mean = np.bincount(inv, weights=resid) / cnt
        notch = np.zeros(bonds.shape[0], dtype=np.int64)
        notch[inv] = st.notch
        iss = np.zeros(bonds.shape[0], dtype=np.int64)
        iss[inv] = st.issuer_idx
        known = bonds >= 0
        bonds, cnt, r_mean, notch, iss = bonds[known], cnt[known], r_mean[known], notch[known], iss[known]
        self.b_last_resid[bonds] = r_mean
        self.b_last_ord[bonds] = now
        self.b_last_notch[bonds] = notch
        self.b_cnt[bonds] = _decay(self.b_cnt[bonds], self.b_cnt_ord[bonds], now, cfg.count_halflife) + cnt
        self.b_cnt_ord[bonds] = now
        hl = cfg.issuer_halflife
        self.b_w[bonds] = _decay(self.b_w[bonds], self.b_s_ord[bonds], now, hl) + 1.0
        self.b_wr[bonds] = _decay(self.b_wr[bonds], self.b_s_ord[bonds], now, hl) + r_mean
        self.b_s_ord[bonds] = now
        ui, iinv = np.unique(iss, return_inverse=True)
        add_w = np.bincount(iinv).astype(np.float64)
        add_wr = np.bincount(iinv, weights=r_mean)
        self.i_w[ui] = _decay(self.i_w[ui], self.i_s_ord[ui], now, hl) + add_w
        self.i_wr[ui] = _decay(self.i_wr[ui], self.i_s_ord[ui], now, hl) + add_wr
        self.i_s_ord[ui] = now
