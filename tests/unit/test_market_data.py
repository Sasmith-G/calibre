import numpy as np
import pandas as pd
import pytest

from calibre.market.data import DataValidationError, MarketData, format_amortization, parse_amortization
from calibre.market.simulator import SCENARIOS, MarketConfig, simulate


def _clone(d: MarketData, **over) -> dict:
    kw = dict(issuers=d.issuers.copy(), rating_actions=d.rating_actions.copy(), bonds=d.bonds.copy(),
              gsec_bonds=d.gsec_bonds.copy(), gsec_quotes=d.gsec_quotes.copy(), trades=d.trades.copy(),
              holidays=d.holidays, settlement_lag=d.settlement_lag)
    kw.update(over)
    return kw


def test_save_load_round_trip(tmp_path, small_sim):
    d = small_sim.data
    d.save(tmp_path)
    back = MarketData.load(tmp_path)
    assert len(back.trades) == len(d.trades)
    pd.testing.assert_series_equal(back.trades["clean_price"], d.trades["clean_price"], check_names=False)
    assert back.holidays == d.holidays
    assert np.array_equal(back.days, d.days)
    b0 = d.corporate_bonds()
    b1 = back.corporate_bonds()
    for k in list(b0)[:25]:
        assert b0[k].schedule.amounts.tolist() == b1[k].schedule.amounts.tolist()


def test_truth_never_written_to_engine_data(tmp_path, small_sim):
    small_sim.data.save(tmp_path)
    written = {p.name for p in tmp_path.iterdir()}
    assert not any("truth" in n or "fair" in n for n in written)
    for f in tmp_path.glob("*.csv"):
        cols = pd.read_csv(f, nrows=1).columns
        assert not any(c in cols for c in ("true_spread", "contaminated", "fair_spread"))


@pytest.mark.parametrize(
    "target, mutate, msg",
    [
        ("issuers", lambda df: df.assign(sector="CRYPTO"), "unknown sector"),
        ("issuers", lambda df: df.assign(rating="Z"), "unknown rating"),
        ("bonds", lambda df: pd.concat([df, df.iloc[:1]]), "duplicate bond_id"),
        ("bonds", lambda df: df.assign(freq=3), "freq"),
        ("bonds", lambda df: df.drop(columns=["coupon"]), "missing columns"),
        ("trades", lambda df: df.assign(size_cr=-1.0), "size_cr"),
        ("trades", lambda df: df.assign(clean_price=np.inf), "finite"),
        ("trades", lambda df: df.assign(bond_id="NOPE"), "unknown bond_id"),
        ("gsec_bonds", lambda df: df.iloc[:4], ">= 6 benchmarks"),
    ],
)
def test_validation_rejects_bad_inputs(small_sim, target, mutate, msg):
    kw = _clone(small_sim.data)
    kw[target] = mutate(kw[target])
    with pytest.raises(DataValidationError, match=msg):
        MarketData(**kw)


def test_amortization_codec_round_trip():
    import datetime as dt

    am = ((dt.date(2028, 1, 10), 30.0), (dt.date(2030, 1, 10), 70.0))
    assert parse_amortization(format_amortization(am)) == am
    assert parse_amortization("") == () and parse_amortization(float("nan")) == ()


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_every_scenario_simulates_valid_data(scenario):
    sim = simulate(MarketConfig(seed=5, scenario=scenario, n_days=40, n_issuers=30))
    assert len(sim.data.trades) > 50
    assert sim.truth.fair_spread.shape == (len(sim.data.bonds), 40)
    assert np.isfinite(sim.truth.fair_spread).all()


def test_simulator_is_seed_deterministic():
    a = simulate(MarketConfig(seed=3, n_days=30, n_issuers=20)).data.trades
    b = simulate(MarketConfig(seed=3, n_days=30, n_issuers=20)).data.trades
    pd.testing.assert_frame_equal(a, b)


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError):
        _ = MarketConfig(scenario="nope").spec
