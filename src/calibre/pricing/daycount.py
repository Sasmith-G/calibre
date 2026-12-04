"""Day-count conventions, vectorised over ``numpy.datetime64[D]`` arrays.

Conventions follow the ISDA 2006 Definitions (section 4.16):

* ``ACT/365F``      actual days / 365
* ``ACT/360``       actual days / 360
* ``ACT/ACT-ISDA``  days in leap years / 366 + days in non-leap years / 365
                    (the convention SEBI mandates for Indian corporate debt)
* ``ACT/ACT-ICMA``  days / (freq * days in the reference coupon period)
* ``30/360``        ISDA "bond basis": D1=31->30; D2=31->30 only if D1>=30
* ``30E/360``       Eurobond basis: D1=31->30; D2=31->30

All functions accept scalars or arrays and broadcast like numpy ufuncs.
"""

from __future__ import annotations

import datetime as _dt
from enum import Enum

import numpy as np

__all__ = ["DayCount", "to_d64", "year_fraction", "day_count_days", "ymd"]


class DayCount(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"

    @property
    def is_thirty(self) -> bool:
        return self in (DayCount.THIRTY_360, DayCount.THIRTY_E_360)


def to_d64(x) -> np.ndarray:
    """Coerce dates / strings / datetime64 (scalar or array) to ``datetime64[D]``."""
    if isinstance(x, np.ndarray) and x.dtype == "datetime64[D]":
        return x
    if isinstance(x, (_dt.date, str, np.datetime64)):
        return np.datetime64(x, "D")
    return np.asarray(x, dtype="datetime64[D]")


def ymd(d: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised (year, month, day) extraction from datetime64[D]."""
    d = to_d64(d)
    months = d.astype("datetime64[M]")
    y = months.astype("datetime64[Y]").astype(np.int64) + 1970
    m = months.astype(np.int64) % 12 + 1
    day = (d - months.astype("datetime64[D]")).astype(np.int64) + 1
    return y, m, day


def _act_days(d1, d2) -> np.ndarray:
    return (to_d64(d2) - to_d64(d1)).astype(np.int64)


def _is_leap(y: np.ndarray) -> np.ndarray:
    return ((y % 4 == 0) & (y % 100 != 0)) | (y % 400 == 0)


def _thirty_days(d1, d2, european: bool) -> np.ndarray:
    y1, m1, dd1 = ymd(d1)
    y2, m2, dd2 = ymd(d2)
    dd1 = np.where(dd1 == 31, 30, dd1)
    if european:
        dd2 = np.where(dd2 == 31, 30, dd2)
    else:
        dd2 = np.where((dd2 == 31) & (dd1 >= 30), 30, dd2)
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def _act_act_isda(d1, d2) -> np.ndarray:
    d1 = to_d64(d1)
    d2 = to_d64(d2)
    d1, d2 = np.broadcast_arrays(d1, d2)
    sign = np.where(d2 >= d1, 1.0, -1.0)
    lo = np.minimum(d1, d2)
    hi = np.maximum(d1, d2)
    y1, _, _ = ymd(lo)
    y2, _, _ = ymd(hi)
    den1 = np.where(_is_leap(y1), 366.0, 365.0)
    den2 = np.where(_is_leap(y2), 366.0, 365.0)
    # 1 Jan of the year following lo, and 1 Jan of hi's year
    jan_next = (y1 + 1 - 1970).astype("datetime64[Y]").astype("datetime64[D]")
    jan_hi = (y2 - 1970).astype("datetime64[Y]").astype("datetime64[D]")
    same_year = y1 == y2
    part_same = _act_days(lo, hi) / den1
    part_split = (
        _act_days(lo, jan_next) / den1
        + (y2 - y1 - 1).astype(np.float64)
        + _act_days(jan_hi, hi) / den2
    )
    out = np.where(same_year, part_same, part_split) * sign
    return out


def day_count_days(dc: DayCount, d1, d2) -> np.ndarray:
    """Day count numerator under ``dc`` (30-day months for 30/360 variants)."""
    dc = DayCount(dc)
    if dc == DayCount.THIRTY_360:
        return _thirty_days(d1, d2, european=False).astype(np.float64)
    if dc == DayCount.THIRTY_E_360:
        return _thirty_days(d1, d2, european=True).astype(np.float64)
    return _act_days(d1, d2).astype(np.float64)


def year_fraction(
    dc: DayCount,
    d1,
    d2,
    ref_start=None,
    ref_end=None,
    freq: int | np.ndarray | None = None,
) -> np.ndarray:
    """Year fraction between ``d1`` and ``d2``.

    ``ref_start``/``ref_end``/``freq`` are required only for ACT/ACT-ICMA, where
    the denominator is ``freq * days(ref_start, ref_end)`` (the *notional regular
    coupon period* containing the accrual - this is what makes stub periods
    accrue correctly).
    """
    dc = DayCount(dc)
    if dc == DayCount.ACT_365F:
        return _act_days(d1, d2) / 365.0
    if dc == DayCount.ACT_360:
        return _act_days(d1, d2) / 360.0
    if dc == DayCount.ACT_ACT_ISDA:
        return _act_act_isda(d1, d2)
    if dc.is_thirty:
        return day_count_days(dc, d1, d2) / 360.0
    if dc == DayCount.ACT_ACT_ICMA:
        if ref_start is None or ref_end is None or freq is None:
            raise ValueError("ACT/ACT-ICMA requires ref_start, ref_end and freq")
        ref_days = _act_days(ref_start, ref_end).astype(np.float64)
        if np.any(ref_days <= 0):
            raise ValueError("ICMA reference period must have positive length")
        return _act_days(d1, d2) / (np.asarray(freq, dtype=np.float64) * ref_days)
    raise ValueError(f"unsupported day count {dc!r}")  # pragma: no cover
