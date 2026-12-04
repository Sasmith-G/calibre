import datetime as dt

import numpy as np
import pytest
from hypothesis import given, strategies as st

from calibre.pricing.daycount import DayCount, year_fraction

D = dt.date


def yf(dc, a, b, **kw):
    return float(year_fraction(dc, np.datetime64(a), np.datetime64(b), **kw))


# ISDA 2006 / ISDA "EMU and market conventions" worked example (1 Nov 2003 -> 1 May 2004)
def test_act_act_isda_reference_example():
    assert yf(DayCount.ACT_ACT_ISDA, D(2003, 11, 1), D(2004, 5, 1)) == pytest.approx(
        61 / 365 + 121 / 366, abs=1e-15
    )


def test_act_act_icma_regular_period_is_exactly_one_over_freq():
    a, b = np.datetime64("2003-11-01"), np.datetime64("2004-05-01")
    assert float(year_fraction(DayCount.ACT_ACT_ICMA, a, b, a, b, 2)) == pytest.approx(0.5, abs=1e-15)


def test_act_act_icma_requires_reference_period():
    with pytest.raises(ValueError):
        year_fraction(DayCount.ACT_ACT_ICMA, np.datetime64("2020-01-01"), np.datetime64("2020-06-01"))


@pytest.mark.parametrize(
    "dc,a,b,days",
    [
        (DayCount.THIRTY_360, D(2007, 1, 31), D(2007, 2, 28), 28),
        (DayCount.THIRTY_360, D(2007, 1, 30), D(2007, 3, 31), 60),  # D1>=30 => D2 31->30
        (DayCount.THIRTY_360, D(2007, 2, 28), D(2007, 3, 31), 33),  # D1<30 => D2 stays 31
        (DayCount.THIRTY_E_360, D(2007, 2, 28), D(2007, 3, 31), 32),  # E: D2 31->30 always
        (DayCount.THIRTY_E_360, D(2007, 1, 31), D(2007, 3, 31), 60),
    ],
)
def test_thirty_360_variants(dc, a, b, days):
    assert yf(dc, a, b) == pytest.approx(days / 360, abs=1e-15)


def test_act_fixed_conventions():
    assert yf(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == pytest.approx(366 / 365)
    assert yf(DayCount.ACT_360, D(2024, 1, 1), D(2024, 7, 1)) == pytest.approx(182 / 360)


def test_vectorised_matches_scalar():
    a = np.array(["2020-01-15", "2021-03-31", "2023-12-31"], dtype="datetime64[D]")
    b = np.array(["2020-07-15", "2024-02-29", "2024-01-01"], dtype="datetime64[D]")
    for dc in (DayCount.ACT_ACT_ISDA, DayCount.THIRTY_360, DayCount.THIRTY_E_360, DayCount.ACT_365F):
        vec = year_fraction(dc, a, b)
        for i in range(3):
            assert vec[i] == pytest.approx(float(year_fraction(dc, a[i], b[i])), abs=1e-15)


dates = st.dates(min_value=D(1995, 1, 1), max_value=D(2070, 12, 31))


@given(dates, dates, dates)
def test_act_act_isda_is_additive(a, b, c):
    """Invariant: ACT conventions are additive over adjacent intervals."""
    a, b, c = sorted([a, b, c])
    whole = yf(DayCount.ACT_ACT_ISDA, a, c)
    parts = yf(DayCount.ACT_ACT_ISDA, a, b) + yf(DayCount.ACT_ACT_ISDA, b, c)
    assert whole == pytest.approx(parts, abs=1e-12)


@given(dates, dates)
def test_act_act_isda_antisymmetric_and_bounded(a, b):
    f = yf(DayCount.ACT_ACT_ISDA, a, b)
    assert f == pytest.approx(-yf(DayCount.ACT_ACT_ISDA, b, a), abs=1e-12)
    days = abs((b - a).days)
    assert days / 366 - 1e-12 <= abs(f) <= days / 365 + 1e-12
