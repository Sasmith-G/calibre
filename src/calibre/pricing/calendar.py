"""Business-day calendar and date-roll conventions (vectorised via numpy busday)."""

from __future__ import annotations

from enum import Enum
from typing import Iterable

import numpy as np

from .daycount import to_d64

__all__ = ["BusinessDayConvention", "BusinessCalendar", "WEEKEND_ONLY"]


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


_ROLL = {
    BusinessDayConvention.FOLLOWING: "forward",
    BusinessDayConvention.MODIFIED_FOLLOWING: "modifiedfollowing",
    BusinessDayConvention.PRECEDING: "backward",
    BusinessDayConvention.MODIFIED_PRECEDING: "modifiedpreceding",
}


class BusinessCalendar:
    """Mon-Fri working week plus an explicit holiday set.

    Immutable after construction; safe to share across threads.
    """

    __slots__ = ("_cal", "_holidays")

    def __init__(self, holidays: Iterable = ()):
        hol = np.unique(to_d64(np.asarray(list(holidays), dtype="datetime64[D]")))
        self._holidays = hol
        self._cal = np.busdaycalendar(weekmask="1111100", holidays=hol)

    @property
    def holidays(self) -> np.ndarray:
        return self._holidays.copy()

    def is_business_day(self, d) -> np.ndarray:
        return np.is_busday(to_d64(d), busdaycal=self._cal)

    def adjust(self, d, convention: BusinessDayConvention) -> np.ndarray:
        convention = BusinessDayConvention(convention)
        d = to_d64(d)
        if convention == BusinessDayConvention.UNADJUSTED:
            return d
        return np.busday_offset(d, 0, roll=_ROLL[convention], busdaycal=self._cal)

    def add_business_days(self, d, n) -> np.ndarray:
        """Move ``n`` business days from ``d`` (rolling forward first if needed)."""
        return np.busday_offset(to_d64(d), n, roll="forward", busdaycal=self._cal)

    def business_days_between(self, d1, d2) -> np.ndarray:
        return np.busday_count(to_d64(d1), to_d64(d2), busdaycal=self._cal)

    def business_day_range(self, start, n: int) -> np.ndarray:
        """``n`` consecutive business days starting at (or after) ``start``."""
        first = self.add_business_days(start, 0)
        return np.busday_offset(first, np.arange(n), roll="forward", busdaycal=self._cal)


WEEKEND_ONLY = BusinessCalendar()
