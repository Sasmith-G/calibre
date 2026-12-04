"""Bond term sheet and coupon schedule generation.

Schedule conventions (matching Indian corporate-debt practice where relevant):

* Coupon dates are generated *backward* from maturity in steps of 12/freq
  months, anchored on the maturity date (no cumulative day drift). With the
  end-of-month rule, a month-end maturity produces month-end coupon dates.
* If the issue date is not a regular date the first period is a *short stub*
  (odd first coupon). ACT/ACT-ICMA stubs accrue against the notional regular
  period that ends on the first coupon date.
* Accrual uses *unadjusted* dates; payments roll by ``payment_convention``
  (SEBI: interest on a holiday is paid the next working day, accrual to the
  original date). Redemption rolls by ``maturity_convention`` (SEBI: preceding).
* Coupons accrue on the notional outstanding at the start of each period, so
  amortising (staggered-redemption) structures are priced exactly.
* Zero-coupon (``freq == 0``) bonds have one period from issue to maturity.
"""

from __future__ import annotations

import datetime as _dt
import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from .calendar import WEEKEND_ONLY, BusinessCalendar, BusinessDayConvention
from .daycount import DayCount, day_count_days, to_d64, year_fraction

__all__ = ["Bond", "Schedule", "add_months", "is_month_end", "ALLOWED_FREQUENCIES"]

ALLOWED_FREQUENCIES = (0, 1, 2, 4, 12)


def _days_in_month(y: int, m: int) -> int:
    if m == 12:
        return 31
    return (_dt.date(y, m + 1, 1) - _dt.date(y, m, 1)).days


def is_month_end(d: _dt.date) -> bool:
    return d.day == _days_in_month(d.year, d.month)


def add_months(d: _dt.date, n: int, eom: bool = False) -> _dt.date:
    """Calendar month arithmetic with day clamping and optional end-of-month rule."""
    total = d.year * 12 + (d.month - 1) + n
    y, m = divmod(total, 12)
    m += 1
    dim = _days_in_month(y, m)
    if eom and is_month_end(d):
        return _dt.date(y, m, dim)
    return _dt.date(y, m, min(d.day, dim))


@dataclass(frozen=True)
class Bond:
    """Immutable term sheet. Amounts are per 100 of original face value."""

    bond_id: str
    issue_date: _dt.date
    maturity_date: _dt.date
    coupon: float  # annual rate as decimal, e.g. 0.0785
    freq: int  # coupons per year; 0 = zero-coupon
    day_count: DayCount = DayCount.ACT_ACT_ISDA
    payment_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    maturity_convention: BusinessDayConvention = BusinessDayConvention.PRECEDING
    eom: bool = True
    # Staggered redemption: tuple of (date, percent of ORIGINAL face). Must sum
    # to 100 and include the maturity date. Empty tuple = bullet.
    amortization: tuple[tuple[_dt.date, float], ...] = ()
    calendar: BusinessCalendar = field(default=WEEKEND_ONLY, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.freq not in ALLOWED_FREQUENCIES:
            raise ValueError(f"freq must be one of {ALLOWED_FREQUENCIES}, got {self.freq}")
        if not self.maturity_date > self.issue_date:
            raise ValueError("maturity_date must be after issue_date")
        if not (math.isfinite(self.coupon) and 0.0 <= self.coupon < 1.0):
            raise ValueError("coupon must be a finite decimal rate in [0, 1)")
        if self.freq == 0 and self.coupon != 0.0:
            raise ValueError("zero-coupon bond (freq=0) must have coupon 0")
        object.__setattr__(self, "day_count", DayCount(self.day_count))
        object.__setattr__(self, "payment_convention", BusinessDayConvention(self.payment_convention))
        object.__setattr__(self, "maturity_convention", BusinessDayConvention(self.maturity_convention))
        if self.amortization:
            total = sum(p for _, p in self.amortization)
            if not math.isclose(total, 100.0, abs_tol=1e-9):
                raise ValueError(f"amortization must sum to 100, got {total}")
            dates = [d for d, _ in self.amortization]
            if dates != sorted(dates) or len(set(dates)) != len(dates):
                raise ValueError("amortization dates must be strictly increasing")
            if dates[-1] != self.maturity_date:
                raise ValueError("final amortization date must equal maturity_date")
            if any(p <= 0 for _, p in self.amortization):
                raise ValueError("amortization amounts must be positive")

    @cached_property
    def schedule(self) -> "Schedule":
        return Schedule.build(self)


@dataclass(frozen=True)
class Schedule:
    """Per-period arrays (length P). Amounts per 100 original face."""

    acc_start: np.ndarray  # unadjusted accrual start
    acc_end: np.ndarray  # unadjusted accrual end
    pay: np.ndarray  # adjusted payment date
    ref_start: np.ndarray  # ICMA notional regular period start
    ref_end: np.ndarray  # ICMA notional regular period end
    notional: np.ndarray  # outstanding at period start
    coupon_amt: np.ndarray
    principal_amt: np.ndarray
    period_len: np.ndarray  # length in regular periods (1.0 regular, <1 short stub)
    day_count: DayCount
    freq: int
    coupon: float

    @property
    def n_periods(self) -> int:
        return int(self.acc_start.shape[0])

    @property
    def amounts(self) -> np.ndarray:
        return self.coupon_amt + self.principal_amt

    @classmethod
    def build(cls, bond: Bond) -> "Schedule":
        if bond.freq == 0:
            ends = [bond.maturity_date]
            starts = [bond.issue_date]
            refs = [(bond.issue_date, bond.maturity_date)]
        else:
            step = 12 // bond.freq
            eom = bond.eom and is_month_end(bond.maturity_date)
            regular: list[_dt.date] = [bond.maturity_date]
            k = 1
            while True:
                d = add_months(bond.maturity_date, -k * step, eom)
                if d <= bond.issue_date:
                    break
                regular.append(d)
                k += 1
                if k > 12 * 200:  # pragma: no cover - defensive
                    raise ValueError("schedule generation did not terminate")
            regular.reverse()
            ends = regular
            starts = [bond.issue_date] + regular[:-1]
            refs = []
            for i, (s, e) in enumerate(zip(starts, ends)):
                if i == 0:
                    # Notional regular period ending at the first coupon date.
                    refs.append((add_months(e, -step, eom), e))
                else:
                    refs.append((s, e))

        acc_start = to_d64(np.array(starts, dtype="datetime64[D]"))
        acc_end = to_d64(np.array(ends, dtype="datetime64[D]"))
        ref_start = to_d64(np.array([r[0] for r in refs], dtype="datetime64[D]"))
        ref_end = to_d64(np.array([r[1] for r in refs], dtype="datetime64[D]"))
        P = len(ends)

        # Principal flows
        principal = np.zeros(P)
        if bond.amortization:
            idx = {d: i for i, d in enumerate(ends)}
            for d, pct in bond.amortization:
                if d not in idx:
                    raise ValueError(f"amortization date {d} is not a coupon date")
                principal[idx[d]] += pct
        else:
            principal[-1] = 100.0
        notional = 100.0 - np.concatenate([[0.0], np.cumsum(principal)[:-1]])

        # Coupon amounts: notional * c * yf(period)
        if bond.freq == 0:
            coupon_amt = np.zeros(P)
            period_len = np.ones(P)
        else:
            yf = year_fraction(
                bond.day_count, acc_start, acc_end, ref_start, ref_end, bond.freq
            )
            coupon_amt = notional * bond.coupon * np.asarray(yf, dtype=np.float64)
            period_len = day_count_days(bond.day_count, acc_start, acc_end) / day_count_days(
                bond.day_count, ref_start, ref_end
            )

        pay = bond.calendar.adjust(acc_end, bond.payment_convention)
        pay = pay.copy()
        pay[-1] = bond.calendar.adjust(acc_end[-1], bond.maturity_convention)
        for arr in (acc_start, acc_end, pay, ref_start, ref_end, notional, coupon_amt, principal, period_len):
            arr.setflags(write=False)
        return cls(
            acc_start=acc_start,
            acc_end=acc_end,
            pay=pay,
            ref_start=ref_start,
            ref_end=ref_end,
            notional=notional,
            coupon_amt=coupon_amt,
            principal_amt=principal,
            period_len=np.asarray(period_len, dtype=np.float64),
            day_count=bond.day_count,
            freq=bond.freq,
            coupon=bond.coupon,
        )
