"""Adversarial behaviour of the fat-finger print filter."""

import numpy as np

from calibre.inference.config import EngineConfig
from calibre.inference.matrix import MATRIX_DIM
from calibre.inference.state import MarketState
from calibre.inference.universe import StaticRows


def _rows(n, sector=2, notch=5, bond=None):
    return StaticRows(
        bond_idx=np.arange(n) if bond is None else np.asarray(bond), issuer_idx=np.zeros(n, int),
        sector=np.full(n, sector), seniority=np.ones(n, int), notch=np.full(n, notch),
        ttm=np.full(n, 3.0), log_size=np.full(n, np.log(200.0)), coupon=np.full(n, 0.08),
    )


def _state(n_bonds=50):
    st = MarketState(n_bonds, 5, EngineConfig())
    st.n_matrix_fits = 1  # pretend the matrix has been fitted once
    st.theta = np.zeros(MATRIX_DIM)
    st.theta[0] = 200.0  # flat 200bp grid
    # every bond last printed at its matrix level 2 days ago
    st.b_last_resid[:] = 0.0
    st.b_last_ord[:] = 98
    st.band_scale[:] = 10.0  # robust residual scale already learned: threshold ~ 84bp
    return st


def test_isolated_fat_finger_rejected_genuine_neighbours_kept():
    st = _state()
    rows = _rows(10)
    fb = st.features(rows, 100, np.full(10, -1))
    y = np.full(10, 203.0)
    y[4] = 900.0
    acc = st.screen(rows, fb, y, np.ones(10, bool), 100)
    assert not acc[4] and acc[np.arange(10) != 4].all()


def test_sector_wide_repricing_is_not_rejected():
    """A genuine +250bp sector move shows up in every print: the same-day move
    estimate absorbs it, so the filter must not throw the market away."""
    st = _state()
    rows = _rows(12)
    fb = st.features(rows, 100, np.full(12, -1))
    y = 450.0 + np.random.default_rng(0).normal(0, 5, 12)
    acc = st.screen(rows, fb, y, np.ones(12, bool), 100)
    assert acc.all()


def test_unsolvable_print_always_rejected():
    st = _state()
    rows = _rows(3)
    fb = st.features(rows, 100, np.full(3, -1))
    acc = st.screen(rows, fb, np.array([200.0, np.nan, 201.0]), np.array([True, False, True]), 100)
    assert acc.tolist() == [True, False, True]


def test_confirmation_breaks_rejection_death_spiral():
    """A bond genuinely re-prices +150bp on its own (idiosyncratic news). The
    first print is rejected; an independent confirming print within the window
    must be accepted, after which the bond's state follows the market."""
    st = _state()
    one = _rows(1, bond=[7])
    fb = st.features(one, 100, np.array([-1]))
    assert not st.screen(one, fb, np.array([350.0]), np.array([True]), 100)[0]
    fb = st.features(one, 103, np.array([-1]))
    assert st.screen(one, fb, np.array([352.0]), np.array([True]), 103)[0]
    # a *different* wild print does not confirm a pending fat finger
    st2 = _state()
    fb = st2.features(one, 100, np.array([-1]))
    st2.screen(one, fb, np.array([900.0]), np.array([True]), 100)
    fb = st2.features(one, 101, np.array([-1]))
    assert not st2.screen(one, fb, np.array([350.0]), np.array([True]), 101)[0]


def test_same_day_independent_prints_confirm_each_other():
    st = _state()
    rows = _rows(2, bond=[3, 3])
    fb = st.features(rows, 100, np.full(2, -1))
    acc = st.screen(rows, fb, np.array([360.0, 361.5]), np.ones(2, bool), 100)
    assert acc.all()


def test_stale_expectation_gets_wider_tolerance():
    fresh, stale = _state(), _state()
    stale.b_last_ord[:] = 100 - 200  # last print 200 business days ago
    rows = _rows(1, bond=[0])
    y = np.array([200.0 + 140.0])
    a = fresh.screen(rows, fresh.features(rows, 100, np.array([-1])), y, np.array([True]), 100)[0]
    b = stale.screen(rows, stale.features(rows, 100, np.array([-1])), y, np.array([True]), 100)[0]
    assert not a and b


def test_no_screening_before_first_matrix_fit():
    st = MarketState(5, 1, EngineConfig())
    rows = _rows(3)
    fb = st.features(rows, 10, np.full(3, -1))
    assert st.screen(rows, fb, np.array([50.0, 5000.0, 900.0]), np.ones(3, bool), 10).all()
