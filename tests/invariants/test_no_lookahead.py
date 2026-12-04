"""Leakage & determinism invariants of the streaming pipeline."""

import numpy as np
import pandas as pd

from calibre.inference.pipeline import StreamingPipeline
from calibre.market.data import MarketData

CUT = 33  # perturb every print on or after this business day


def _perturbed(data: MarketData, cut_day) -> MarketData:
    rng = np.random.default_rng(99)
    t = data.trades.copy()
    future = pd.to_datetime(t["date"]).dt.date >= cut_day
    t.loc[future, "clean_price"] = t.loc[future, "clean_price"] + rng.normal(0, 3.0, future.sum())
    return MarketData(data.issuers.copy(), data.rating_actions.copy(), data.bonds.copy(), data.gsec_bonds.copy(),
                      data.gsec_quotes.copy(), t, holidays=data.holidays, settlement_lag=data.settlement_lag)


def test_future_prints_cannot_change_past_or_present_predictions(small_sim, small_pipeline, fast_cfg):
    base = small_pipeline
    cut_day = pd.Timestamp(base.days[CUT]).date()
    pert = StreamingPipeline(_perturbed(small_sim.data, cut_day), fast_cfg).run()
    upto = base.obs.day_idx <= CUT  # day CUT itself: predicted from information < CUT
    assert upto.sum() > 0 and (~upto).sum() > 0
    np.testing.assert_array_equal(base.X[upto], pert.X[upto])
    np.testing.assert_array_equal(base.yhat[upto], pert.yhat[upto])
    for m in base.lo:
        np.testing.assert_array_equal(base.lo[m][upto], pert.lo[m][upto])
        np.testing.assert_array_equal(base.hi[m][upto], pert.hi[m][upto])
    # sanity: the perturbation does change the future
    assert not np.allclose(np.nan_to_num(base.X[~upto]), np.nan_to_num(pert.X[~upto]))


def test_pipeline_is_bitwise_deterministic(small_sim, small_pipeline, fast_cfg):
    again = StreamingPipeline(small_sim.data, fast_cfg).run()
    np.testing.assert_array_equal(small_pipeline.yhat, again.yhat)
    np.testing.assert_array_equal(small_pipeline.sigma, again.sigma)
    for m in small_pipeline.lo:
        np.testing.assert_array_equal(small_pipeline.lo[m], again.lo[m])
    assert [s.version for s in small_pipeline.snapshots] == [s.version for s in again.snapshots]


def test_no_prediction_before_first_snapshot(small_pipeline, fast_cfg):
    early = small_pipeline.obs.day_idx <= fast_cfg.warmup_days
    assert not small_pipeline.predicted[early].any()
    assert small_pipeline.predicted[~early].all()


def test_training_never_uses_rows_after_snapshot_date(small_pipeline):
    days = small_pipeline.days
    for s in small_pipeline.snapshots:
        assert np.datetime64(s.calib_days[1]) <= s.trained_through
        assert np.datetime64(s.train_days[1]) < np.datetime64(s.calib_days[0]) or s.train_days == s.calib_days
        assert s.trained_through in days
