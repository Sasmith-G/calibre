import datetime as dt

import numpy as np
import pytest

from calibre.pricing.bond import Bond, add_months
from calibre.pricing.calendar import BusinessCalendar, BusinessDayConvention
from calibre.pricing.daycount import DayCount

D = dt.date


def test_add_months_clamps_and_eom():
    assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)
    assert add_months(D(2023, 2, 28), 6, eom=True) == D(2023, 8, 31)
    assert add_months(D(2023, 2, 28), 6, eom=False) == D(2023, 8, 28)
    assert add_months(D(2023, 3, 15), -15) == D(2021, 12, 15)


def test_regular_semiannual_schedule():
    b = Bond("X", D(2020, 6, 15), D(2025, 6, 15), 0.08, 2, DayCount.THIRTY_360)
    s = b.schedule
    assert s.n_periods == 10
    assert s.acc_start[0] == np.datetime64("2020-06-15")
    assert s.acc_end[-1] == np.datetime64("2025-06-15")
    assert np.all(s.acc_end[:-1] == s.acc_start[1:])  # contiguous
    np.testing.assert_allclose(s.coupon_amt, 4.0)  # 30/360 regular period = exactly c/2
    assert s.principal_amt.sum() == 100.0


def test_eom_rule_month_end_maturity():
    b = Bond("X", D(2020, 1, 1), D(2030, 2, 28), 0.07, 2, DayCount.ACT_ACT_ICMA, eom=True)
    ends = b.schedule.acc_end
    assert np.datetime64("2029-08-31") in ends
    b2 = Bond("X", D(2020, 1, 1), D(2030, 2, 28), 0.07, 2, DayCount.ACT_ACT_ICMA, eom=False)
    assert np.datetime64("2029-08-28") in b2.schedule.acc_end


def test_short_first_stub_icma_accrues_against_notional_period():
    b = Bond("X", D(2025, 3, 15), D(2030, 6, 30), 0.09, 2, DayCount.ACT_ACT_ICMA)
    s = b.schedule
    assert s.acc_start[0] == np.datetime64("2025-03-15")
    assert s.acc_end[0] == np.datetime64("2025-06-30")
    assert s.ref_start[0] == np.datetime64("2024-12-31")
    stub_days = (D(2025, 6, 30) - D(2025, 3, 15)).days
    ref_days = (D(2025, 6, 30) - D(2024, 12, 31)).days
    assert s.coupon_amt[0] == pytest.approx(100 * 0.09 * stub_days / (2 * ref_days))
    assert 0 < s.period_len[0] < 1
    np.testing.assert_allclose(s.coupon_amt[1:], 4.5)


def test_business_day_rolls_sebi_style():
    # 2027-06-12 is a Saturday: coupon paid Monday 14th, redemption Friday 11th.
    b = Bond("X", D(2024, 6, 12), D(2027, 6, 12), 0.08, 1, DayCount.ACT_ACT_ISDA)
    s = b.schedule
    assert s.pay[-1] == np.datetime64("2027-06-11")
    assert s.acc_end[-1] == np.datetime64("2027-06-12")  # accrual unadjusted
    # 2026-06-12 is a Friday (no roll); 2025-06-12 is Thursday
    cal = BusinessCalendar([D(2026, 6, 12)])  # make it a holiday
    b2 = Bond("X", D(2024, 6, 12), D(2027, 6, 12), 0.08, 1, DayCount.ACT_ACT_ISDA, calendar=cal)
    assert np.datetime64("2026-06-15") in b2.schedule.pay


def test_amortising_coupons_on_outstanding_notional():
    am = ((D(2028, 1, 10), 30.0), (D(2029, 1, 10), 30.0), (D(2030, 1, 10), 40.0))
    b = Bond("X", D(2025, 1, 10), D(2030, 1, 10), 0.10, 1, DayCount.THIRTY_360, amortization=am)
    s = b.schedule
    np.testing.assert_allclose(s.notional, [100, 100, 100, 70, 40])
    np.testing.assert_allclose(s.coupon_amt, [10, 10, 10, 7, 4])
    assert s.principal_amt.sum() == pytest.approx(100.0)


def test_zero_coupon_schedule():
    b = Bond("Z", D(2025, 1, 1), D(2030, 1, 1), 0.0, 0)
    s = b.schedule
    assert s.n_periods == 1 and s.coupon_amt[0] == 0 and s.principal_amt[0] == 100


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(freq=3),
        dict(coupon=-0.01),
        dict(coupon=float("nan")),
        dict(maturity_date=D(2019, 1, 1)),
        dict(freq=0, coupon=0.05),
        dict(amortization=((D(2030, 1, 1), 50.0),)),
        dict(amortization=((D(2029, 1, 1), 50.0), (D(2028, 1, 1), 50.0))),
    ],
)
def test_term_sheet_validation_rejects_bad_input(kwargs):
    base = dict(bond_id="X", issue_date=D(2020, 1, 1), maturity_date=D(2030, 1, 1), coupon=0.07, freq=1)
    base.update(kwargs)
    with pytest.raises(ValueError):
        Bond(**base)


def test_schedule_arrays_are_immutable():
    s = Bond("X", D(2020, 1, 1), D(2030, 1, 1), 0.07, 1).schedule
    with pytest.raises(ValueError):
        s.coupon_amt[0] = 1.0


def test_business_convention_enum_round_trip():
    assert BusinessDayConvention("PRECEDING") is BusinessDayConvention.PRECEDING
