import datetime as dt

import numpy as np
import pytest
from hypothesis import assume, given, settings, strategies as st

from calibre.pricing.analytics import price_bounds_from_spread, spread_from_clean, value_from_spread
from calibre.pricing.bond import Bond
from calibre.pricing.cashflows import batch_for_schedule, build_batch
from calibre.pricing.curve import NSSCurve, NSSParams, nss_zero
from calibre.pricing.daycount import DayCount
from calibre.pricing.kernels import (
    price_from_yield,
    price_from_zspread,
    yield_from_price,
    yield_risk,
    zspread_from_price,
)

D = dt.date
CURVE = NSSCurve(NSSParams(0.071, -0.012, -0.01, 0.008, 1.5, 9.0))


def batch(b: Bond, settle):
    return batch_for_schedule(b.schedule, np.datetime64(settle))


def test_textbook_price_10y_5pct_at_6pct():
    """Classic: 10y 5% semi-annual at 6% YTM, settle on coupon date -> 92.56126."""
    b = Bond("T", D(2020, 1, 15), D(2030, 1, 15), 0.05, 2, DayCount.THIRTY_360)
    cb = batch(b, "2020-01-15")
    assert float(price_from_yield(cb, 0.06)[0]) == pytest.approx(92.561263, abs=1e-6)
    assert cb.accrued[0] == 0.0


def test_par_bond_prices_at_par_on_coupon_date():
    b = Bond("P", D(2021, 3, 1), D(2031, 3, 1), 0.0725, 2, DayCount.ACT_ACT_ICMA)
    cb = batch(b, "2023-03-01")
    assert float(price_from_yield(cb, 0.0725)[0]) == pytest.approx(100.0, abs=1e-10)


def test_zero_coupon_annual_compounding_on_act365_time():
    b = Bond("Z", D(2025, 1, 1), D(2030, 1, 1), 0.0, 0)
    cb = batch(b, "2025-01-01")
    t = (D(2030, 1, 1) - D(2025, 1, 1)).days / 365.0
    assert float(price_from_yield(cb, 0.07)[0]) == pytest.approx(100 / 1.07**t, rel=1e-13)


def test_accrued_interest_act_act_isda():
    b = Bond("A", D(2022, 7, 1), D(2027, 7, 1), 0.08, 1, DayCount.ACT_ACT_ISDA)
    cb = batch(b, "2023-10-09")  # 100 days after 2023-07-01, non-leap year
    assert cb.accrued[0] == pytest.approx(100 * 0.08 * 100 / 365, abs=1e-12)


def test_trade_settling_on_payment_date_excludes_that_flow():
    b = Bond("A", D(2022, 7, 1), D(2027, 7, 1), 0.08, 1, DayCount.THIRTY_360)
    before = batch(b, "2023-06-30")
    on = batch(b, "2023-07-03")  # 2023-07-01 is Saturday -> paid Monday 3rd
    assert before.mask.sum() == 5 and on.mask.sum() == 4


def test_matured_bond_is_invalid_not_crash():
    b = Bond("M", D(2020, 1, 1), D(2022, 1, 1), 0.07, 1)
    cb = batch(b, "2023-01-01")
    assert not cb.valid[0]
    r = yield_from_price(cb, 100.0)
    assert np.isnan(r.value[0]) and not r.converged[0]


def test_unattainable_price_returns_nan():
    b = Bond("U", D(2024, 1, 1), D(2029, 1, 1), 0.07, 1)
    cb = batch(b, "2025-01-01")
    zero = CURVE.zero_rate(cb.times)
    r = zspread_from_price(cb, zero, 1e6)  # absurd fat-finger print
    assert np.isnan(r.value[0]) and not r.converged[0]
    r2 = zspread_from_price(cb, zero, -5.0)
    assert not r2.converged[0]


def test_duration_matches_finite_difference():
    b = Bond("D", D(2023, 5, 10), D(2033, 5, 10), 0.075, 2, DayCount.ACT_ACT_ICMA)
    cb = batch(b, "2025-02-17")
    y, h = 0.081, 1e-6
    risk = yield_risk(cb, y)
    p0 = float(price_from_yield(cb, y)[0])
    up, dn = float(price_from_yield(cb, y + h)[0]), float(price_from_yield(cb, y - h)[0])
    assert float(risk["modified"][0]) == pytest.approx(-(up - dn) / (2 * h) / p0, rel=1e-7)
    assert float(risk["convexity"][0]) == pytest.approx((up - 2 * p0 + dn) / h**2 / p0, rel=1e-3)


def test_build_batch_preserves_row_order_across_bonds():
    b1 = Bond("1", D(2023, 1, 1), D(2028, 1, 1), 0.07, 1)
    b2 = Bond("2", D(2022, 3, 1), D(2040, 3, 1), 0.08, 4)
    settles = np.array(["2025-01-02", "2025-01-02", "2025-06-02", "2026-01-05"], dtype="datetime64[D]")
    scheds = [b1.schedule, b2.schedule, b1.schedule, b2.schedule]
    big = build_batch(scheds, settles)
    for i in range(4):
        single = batch_for_schedule(scheds[i], settles[i])
        assert big.accrued[i] == pytest.approx(single.accrued[0])
        assert float(price_from_yield(big.take([i]), 0.08)[0]) == pytest.approx(
            float(price_from_yield(single, 0.08)[0]), abs=1e-12
        )


# ------------------------------------------------------------ property-based

bond_st = st.builds(
    lambda iss_off, tenor_m, cpn, freq, dc: Bond(
        "H",
        D(2020, 1, 1) + dt.timedelta(days=iss_off),
        D(2020, 1, 1) + dt.timedelta(days=iss_off + tenor_m * 30),
        0.0 if freq == 0 else cpn,
        freq,
        dc,
    ),
    iss_off=st.integers(0, 2000),
    tenor_m=st.integers(3, 480),
    cpn=st.floats(0.0, 0.18),
    freq=st.sampled_from([0, 1, 2, 4, 12]),
    dc=st.sampled_from(list(DayCount)),
)


def _settle_inside(b: Bond, frac: float):
    span = (b.maturity_date - b.issue_date).days
    return np.datetime64(b.issue_date + dt.timedelta(days=int(frac * (span - 5))))


@settings(max_examples=300, deadline=None)
@given(bond_st, st.floats(0.0, 0.99), st.floats(-0.02, 0.35))
def test_yield_price_round_trip(b, frac, y):
    cb = batch_for_schedule(b.schedule, _settle_inside(b, frac))
    assume(cb.valid[0])
    p = price_from_yield(cb, y)
    r = yield_from_price(cb, p)
    assert r.converged[0]
    assert float(r.value[0]) == pytest.approx(y, abs=1e-8)


@settings(max_examples=300, deadline=None)
@given(bond_st, st.floats(0.0, 0.99), st.floats(-150, 3000))
def test_zspread_price_round_trip(b, frac, s_bp):
    cb = batch_for_schedule(b.schedule, _settle_inside(b, frac))
    assume(cb.valid[0])
    zero = CURVE.zero_rate(cb.times)
    p = price_from_zspread(cb, zero, s_bp * 1e-4)
    r = zspread_from_price(cb, zero, p)
    assert r.converged[0]
    assert float(r.value[0]) * 1e4 == pytest.approx(s_bp, abs=1e-5)


@settings(max_examples=200, deadline=None)
@given(bond_st, st.floats(0.0, 0.99), st.floats(-0.01, 0.30), st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_and_convex_in_yield(b, frac, y, h):
    cb = batch_for_schedule(b.schedule, _settle_inside(b, frac))
    assume(cb.valid[0])
    p = [float(price_from_yield(cb, v)[0]) for v in (y - h, y, y + h)]
    assert p[0] > p[1] > p[2]
    assert p[0] + p[2] - 2 * p[1] >= -1e-9


@settings(max_examples=200, deadline=None)
@given(bond_st, st.floats(0.0, 0.99))
def test_accrued_bounded_by_period_coupon(b, frac):
    cb = batch_for_schedule(b.schedule, _settle_inside(b, frac))
    assume(cb.valid[0])
    assert 0.0 <= cb.accrued[0] <= b.schedule.coupon_amt.max() + 1e-12
    assert np.all(cb.times[cb.mask] > 0)
    # periods strictly increase along the remaining cash flows
    per = cb.periods[0][cb.mask[0]]
    assert np.all(np.diff(per) > 0) or per.size <= 1 or b.freq == 0


@settings(max_examples=200, deadline=None)
@given(
    bond_st,
    st.floats(0.0, 0.99),
    st.lists(st.floats(-100, 1500), min_size=3, max_size=3),
)
def test_spread_interval_maps_to_price_interval_with_identical_inclusion(b, frac, xs):
    """Coverage parity invariant: s in [lo,hi] <=> P(s) in [P(hi), P(lo)]."""
    cb = batch_for_schedule(b.schedule, _settle_inside(b, frac))
    assume(cb.valid[0])
    lo, hi, s = sorted(xs[:2]) + [xs[2]]
    p_lo, p_hi = price_bounds_from_spread(cb, CURVE, np.array([lo]), np.array([hi]))
    p_s = float(value_from_spread(cb, CURVE, np.array([s])).clean[0])
    in_spread = lo <= s <= hi
    in_price = float(p_lo[0]) - 1e-9 <= p_s <= float(p_hi[0]) + 1e-9
    assume(min(abs(s - lo), abs(s - hi)) > 1e-6)  # avoid float ties at the boundary
    assert in_spread == in_price


def test_infinite_spread_bounds_map_to_price_limits():
    b = Bond("I", D(2024, 1, 1), D(2031, 1, 1), 0.08, 2, DayCount.ACT_ACT_ICMA)
    cb = batch(b, "2025-03-03")
    lo, hi = price_bounds_from_spread(cb, CURVE, np.array([-np.inf]), np.array([np.inf]))
    assert hi[0] == np.inf and lo[0] == pytest.approx(-cb.accrued[0])


def test_spread_from_clean_inverts_value_from_spread():
    b = Bond("S", D(2022, 9, 1), D(2032, 9, 1), 0.0815, 1, DayCount.ACT_ACT_ISDA)
    cb = batch(b, "2025-05-06")
    v = value_from_spread(cb, CURVE, np.array([187.5]))
    s, ok = spread_from_clean(cb, CURVE, v.clean)
    assert ok[0] and float(s[0]) == pytest.approx(187.5, abs=1e-6)
    assert v.cs01[0] > 0 and v.dv01[0] > 0


def test_vectorised_solver_handles_mixed_batch():
    """Valid, matured and unattainable rows coexist without contaminating each other."""
    b = Bond("V", D(2022, 1, 1), D(2030, 1, 1), 0.07, 2, DayCount.ACT_ACT_ICMA)
    m = Bond("M", D(2018, 1, 1), D(2021, 1, 1), 0.07, 2, DayCount.ACT_ACT_ICMA)
    cb = build_batch([b.schedule, m.schedule, b.schedule], np.array(["2025-01-02"] * 3, dtype="datetime64[D]"))
    zero = nss_zero(cb.times, CURVE.params.as_array())
    r = zspread_from_price(cb, zero, np.array([95.0, 100.0, 1e9]))
    assert r.converged.tolist() == [True, False, False]
    assert np.isfinite(r.value[0])
