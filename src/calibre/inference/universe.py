"""Static bond universe, daily sovereign curves and observed trade spreads.

Everything here is a deterministic function of :class:`MarketData` - no
statistical modelling - and is computed once, vectorised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..market.data import MarketData
from ..market.reference import NOTCH, SECTOR_CODE, SENIORITY_CODE
from ..pricing.analytics import spread_from_clean
from ..pricing.bond import Bond
from ..pricing.cashflows import build_batch
from ..pricing.curve import NSSParams, fit_nss

__all__ = ["Universe", "CurveBook", "TradeObservations", "StaticRows", "day_ordinal"]

_EPOCH = np.datetime64("1970-01-01")


def day_ordinal(dates, calendar) -> np.ndarray:
    """Business-day ordinal: a monotone integer clock in which decay is measured."""
    return calendar.business_days_between(_EPOCH, np.asarray(dates, dtype="datetime64[D]")).astype(np.int64)


@dataclass(frozen=True)
class StaticRows:
    """Per-row static descriptors used by the matrix and feature builder."""

    bond_idx: np.ndarray  # -1 = bond unknown to the universe (hypothetical term sheet)
    issuer_idx: np.ndarray  # -1 = issuer unknown
    sector: np.ndarray
    seniority: np.ndarray
    notch: np.ndarray
    ttm: np.ndarray  # years to maturity at valuation
    log_size: np.ndarray
    coupon: np.ndarray

    @property
    def n(self) -> int:
        return int(self.bond_idx.shape[0])

    def take(self, idx) -> "StaticRows":
        return StaticRows(*(getattr(self, f)[idx] for f in self.__dataclass_fields__))


class Universe:
    """Index of corporate bonds and issuers with as-of rating lookup."""

    def __init__(self, data: MarketData):
        self.data = data
        self.calendar = data.calendar
        self.bonds: dict[str, Bond] = data.corporate_bonds()
        self.bond_ids: list[str] = list(data.bonds["bond_id"])
        self.bond_pos = {b: i for i, b in enumerate(self.bond_ids)}
        self.issuer_ids: list[str] = list(data.issuers["issuer_id"])
        self.issuer_pos = {k: i for i, k in enumerate(self.issuer_ids)}
        bdf = data.bonds
        iss = data.issuers.set_index("issuer_id")
        self.bond_issuer = np.array([self.issuer_pos[i] for i in bdf["issuer_id"]], dtype=np.int64)
        self.issuer_sector = np.array([SECTOR_CODE[s] for s in data.issuers["sector"]], dtype=np.int64)
        self.bond_sector = self.issuer_sector[self.bond_issuer]
        self.bond_seniority = np.array([SENIORITY_CODE[s] for s in bdf["seniority"]], dtype=np.int64)
        self.bond_log_size = np.log(bdf["issue_size_cr"].to_numpy(dtype=np.float64))
        self.bond_coupon = bdf["coupon"].to_numpy(dtype=np.float64)
        self.bond_maturity = np.array([np.datetime64(d) for d in bdf["maturity_date"]], dtype="datetime64[D]")
        self.schedules = [self.bonds[b].schedule for b in self.bond_ids]
        self.issuer_name = dict(zip(data.issuers["issuer_id"], data.issuers["name"]))
        self._initial_notch = np.array([NOTCH[r] for r in iss.loc[self.issuer_ids, "rating"]], dtype=np.int64)
        self._asof_cache: dict = {}
        ra = data.rating_actions.sort_values("date", kind="stable")
        self._actions = [
            (np.datetime64(r.date), self.issuer_pos[r.issuer_id], NOTCH[r.rating])
            for r in ra.itertuples(index=False)
            if r.issuer_id in self.issuer_pos
        ]

    @property
    def n_bonds(self) -> int:
        return len(self.bond_ids)

    @property
    def n_issuers(self) -> int:
        return len(self.issuer_ids)

    def notch_asof(self, date) -> tuple[np.ndarray, np.ndarray]:
        """(issuer notch, business-day ordinal of last rating action or -1) as of ``date``.

        Memoised per date (rating actions are immutable); returns read-only arrays."""
        date = np.datetime64(date, "D")
        hit = self._asof_cache.get(date)
        if hit is not None:
            return hit
        out = self._notch_asof_uncached(date)
        for a in out:
            a.setflags(write=False)
        self._asof_cache[date] = out
        return out

    def _notch_asof_uncached(self, date) -> tuple[np.ndarray, np.ndarray]:
        notch = self._initial_notch.copy()
        last = np.full(self.n_issuers, -1, dtype=np.int64)
        for d, i, n in self._actions:
            if d > date:
                break
            notch[i] = n
            last[i] = int(day_ordinal(d, self.calendar))
        return notch, last

    def notch_matrix(self, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorised as-of ratings for every issuer on every day: (NI, D) each."""
        D = days.shape[0]
        notch = np.repeat(self._initial_notch[:, None], D, axis=1)
        last = np.full((self.n_issuers, D), -1, dtype=np.int64)
        for d, i, n in self._actions:
            k = int(np.searchsorted(days, d, side="left"))
            if k < D:
                notch[i, k:] = n
                last[i, k:] = int(day_ordinal(d, self.calendar))
        return notch, last

    def static_rows(self, bond_idx: np.ndarray, valuation_dates: np.ndarray, issuer_notch: np.ndarray) -> StaticRows:
        bond_idx = np.asarray(bond_idx, dtype=np.int64)
        iss = self.bond_issuer[bond_idx]
        ttm = (self.bond_maturity[bond_idx] - np.asarray(valuation_dates, dtype="datetime64[D]")).astype(np.int64) / 365.25
        return StaticRows(
            bond_idx=bond_idx, issuer_idx=iss, sector=self.bond_sector[bond_idx],
            seniority=self.bond_seniority[bond_idx], notch=np.asarray(issuer_notch, dtype=np.int64),
            ttm=np.maximum(ttm, 1.0 / 365.25), log_size=self.bond_log_size[bond_idx],
            coupon=self.bond_coupon[bond_idx],
        )


@dataclass(frozen=True)
class CurveBook:
    days: np.ndarray
    params: np.ndarray  # (D, 6)
    rmse_bp: np.ndarray  # (D,)
    max_abs_bp: np.ndarray

    def index(self, date) -> int:
        """Index of the latest curve on or before ``date`` (as-of lookup)."""
        k = int(np.searchsorted(self.days, np.datetime64(date, "D"), side="right")) - 1
        if k < 0:
            raise KeyError(f"no sovereign curve available on or before {date}")
        return k

    def params_for(self, dates) -> np.ndarray:
        idx = np.searchsorted(self.days, np.asarray(dates, dtype="datetime64[D]"), side="right") - 1
        if np.any(idx < 0):
            raise KeyError("valuation date precedes the first sovereign curve")
        return self.params[idx]

    @classmethod
    def fit(cls, data: MarketData) -> "CurveBook":
        bench = data.benchmark_bonds()
        q = data.gsec_quotes
        params, rmse, mx = [], [], []
        prev: NSSParams | None = None
        for d, grp in q.groupby("date", sort=True):
            settle = data.settle(np.array([np.datetime64(d)] * len(grp)))
            scheds = [bench[b].schedule for b in grp["bond_id"]]
            cb = build_batch(scheds, settle)
            dirty = grp["clean_price"].to_numpy(dtype=np.float64) + cb.accrued
            keep = cb.valid
            fit = fit_nss(cb.take(np.flatnonzero(keep)), dirty[keep], init=prev)
            if prev is not None and fit.rmse_bp > 5.0:  # warm start stuck: fall back to cold multi-start
                cold = fit_nss(cb.take(np.flatnonzero(keep)), dirty[keep])
                fit = cold if cold.rmse_bp < fit.rmse_bp else fit
            prev = fit.curve.params
            params.append(fit.curve.params.as_array())
            rmse.append(fit.rmse_bp)
            mx.append(fit.max_abs_bp)
        return cls(
            days=np.array(sorted(q["date"].unique()), dtype="datetime64[D]"),
            params=np.array(params), rmse_bp=np.array(rmse), max_abs_bp=np.array(mx),
        )


@dataclass(frozen=True)
class TradeObservations:
    """Observed Z-spreads of every trade print (bp) against the same-day curve."""

    trade_id: np.ndarray
    day_idx: np.ndarray  # index into data.days
    bond_idx: np.ndarray
    spread_bp: np.ndarray  # NaN where the print is not attainable (gross error)
    solvable: np.ndarray
    size_cr: np.ndarray
    settle: np.ndarray

    @classmethod
    def compute(cls, data: MarketData, uni: Universe, curves: CurveBook) -> "TradeObservations":
        t = data.trades
        if len(t) == 0:
            e = np.array([], dtype=np.int64)
            return cls(np.array([], dtype=object), e, e, np.array([]), np.array([], bool), np.array([]),
                       np.array([], dtype="datetime64[D]"))
        dates = np.array([np.datetime64(d) for d in t["date"]], dtype="datetime64[D]")
        day_idx = np.searchsorted(curves.days, dates)
        bond_idx = np.array([uni.bond_pos[b] for b in t["bond_id"]], dtype=np.int64)
        settle = data.settle(dates)
        cb = build_batch([uni.schedules[b] for b in bond_idx], settle)
        s_bp, ok = spread_from_clean(cb, curves.params[day_idx], t["clean_price"].to_numpy(dtype=np.float64))
        return cls(
            trade_id=t["trade_id"].to_numpy(), day_idx=day_idx, bond_idx=bond_idx,
            spread_bp=s_bp, solvable=ok, size_cr=t["size_cr"].to_numpy(dtype=np.float64), settle=settle,
        )


def frame_dates(series: pd.Series) -> np.ndarray:
    return np.array([np.datetime64(d) for d in series], dtype="datetime64[D]")
