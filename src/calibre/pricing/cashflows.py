"""Padded cash-flow batches: the data layout every pricing kernel consumes.

A :class:`CashflowBatch` holds ``n`` (bond, settlement date) rows, each with up
to ``m`` remaining cash flows, as dense ``(n, m)`` float arrays plus a boolean
mask. Dense padding trades a little memory for fully vectorised kernels: one
Newton iteration for 20k bonds is a handful of numpy ops instead of 20k Python
loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .bond import Schedule
from .daycount import DayCount, day_count_days, to_d64, year_fraction

__all__ = ["CashflowBatch", "batch_for_schedule", "concat_batches", "build_batch"]


@dataclass(frozen=True)
class CashflowBatch:
    times: np.ndarray  # (n, m) ACT/365F years from settlement to payment
    periods: np.ndarray  # (n, m) street-convention coupon periods from settlement
    amounts: np.ndarray  # (n, m) coupon + principal per 100 original face
    mask: np.ndarray  # (n, m) True where a future cash flow exists
    accrued: np.ndarray  # (n,) accrued interest per 100 original face
    freq: np.ndarray  # (n,) coupon frequency (0 = zero-coupon)
    valid: np.ndarray  # (n,) False if the bond has no remaining cash flows

    @property
    def n(self) -> int:
        return int(self.times.shape[0])

    @property
    def comp_freq(self) -> np.ndarray:
        """Yield compounding frequency (annual for zero-coupon bonds)."""
        return np.where(self.freq == 0, 1, self.freq).astype(np.float64)

    @property
    def yield_periods(self) -> np.ndarray:
        """Exponent used for yield discounting: periods, or years for zeros."""
        return np.where((self.freq == 0)[:, None], self.times, self.periods)

    def take(self, idx) -> "CashflowBatch":
        return CashflowBatch(
            self.times[idx], self.periods[idx], self.amounts[idx], self.mask[idx],
            self.accrued[idx], self.freq[idx], self.valid[idx],
        )


def batch_for_schedule(sch: Schedule, settles) -> CashflowBatch:
    """Cash flows remaining after each settlement date for one bond (vectorised)."""
    settles = np.atleast_1d(to_d64(settles))
    k = settles.shape[0]
    future = sch.pay[None, :] > settles[:, None]  # (k, P)
    valid = future.any(axis=1)
    idx = np.argmax(future, axis=1)  # first remaining period

    a_start = sch.acc_start[idx]
    a_end = sch.acc_end[idx]
    r_s = sch.ref_start[idx]
    r_e = sch.ref_end[idx]
    dc = DayCount(sch.day_count)

    if sch.freq > 0:
        accr_to = np.minimum(settles, a_end)
        started = settles > a_start
        safe_to = np.where(started, accr_to, a_start)
        yf = np.asarray(year_fraction(dc, a_start, safe_to, r_s, r_e, sch.freq), dtype=np.float64)
        accrued = np.where(started & valid, sch.notional[idx] * sch.coupon * yf, 0.0)
        ref_days = day_count_days(dc, r_s, r_e)
        w = np.maximum(day_count_days(dc, settles, a_end) / ref_days, 0.0)
        cum = np.cumsum(sch.period_len)
        periods = w[:, None] + (cum[None, :] - cum[idx][:, None])
    else:
        accrued = np.zeros(k)
        periods = np.zeros((k, sch.n_periods))

    times = (sch.pay[None, :] - settles[:, None]).astype(np.int64) / 365.0
    amounts = np.broadcast_to(sch.amounts, (k, sch.n_periods))
    mask = future
    return CashflowBatch(
        times=np.where(mask, times, 0.0),
        periods=np.where(mask, periods, 0.0),
        amounts=np.where(mask, amounts, 0.0),
        mask=mask,
        accrued=accrued,
        freq=np.full(k, sch.freq, dtype=np.int64),
        valid=valid,
    )


def concat_batches(batches: Sequence[CashflowBatch]) -> CashflowBatch:
    """Stack batches, right-padding cash-flow columns to the widest batch."""
    if not batches:
        raise ValueError("no batches to concatenate")
    m = max(b.times.shape[1] for b in batches)

    def pad(a: np.ndarray, fill) -> np.ndarray:
        w = m - a.shape[1]
        if w == 0:
            return a
        return np.pad(a, ((0, 0), (0, w)), constant_values=fill)

    return CashflowBatch(
        times=np.concatenate([pad(b.times, 0.0) for b in batches]),
        periods=np.concatenate([pad(b.periods, 0.0) for b in batches]),
        amounts=np.concatenate([pad(b.amounts, 0.0) for b in batches]),
        mask=np.concatenate([pad(b.mask, False) for b in batches]),
        accrued=np.concatenate([b.accrued for b in batches]),
        freq=np.concatenate([b.freq for b in batches]),
        valid=np.concatenate([b.valid for b in batches]),
    )


def build_batch(schedules: Sequence[Schedule], settles) -> CashflowBatch:
    """Batch for arbitrary (schedule_i, settle_i) pairs, preserving row order.

    Rows sharing the same schedule object are grouped so each bond's schedule
    is broadcast once - O(#bonds) Python work instead of O(#rows).
    """
    settles = np.atleast_1d(to_d64(settles))
    if len(schedules) != settles.shape[0]:
        raise ValueError("schedules and settles must have equal length")
    groups: dict[int, list[int]] = {}
    sched_by_id: dict[int, Schedule] = {}
    for i, s in enumerate(schedules):
        groups.setdefault(id(s), []).append(i)
        sched_by_id[id(s)] = s
    parts, order = [], []
    for key, rows in groups.items():
        rows_arr = np.asarray(rows)
        parts.append(batch_for_schedule(sched_by_id[key], settles[rows_arr]))
        order.append(rows_arr)
    stacked = concat_batches(parts)
    perm = np.empty(settles.shape[0], dtype=np.int64)
    perm[np.concatenate(order)] = np.arange(settles.shape[0])
    return stacked.take(perm)
