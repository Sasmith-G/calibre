"""Shared fixtures: small, fast market + engine configurations for tests."""

from __future__ import annotations

import pytest

from calibre.inference.config import EngineConfig
from calibre.market.simulator import MarketConfig, simulate

# A compressed engine schedule so pipeline-level tests run in seconds.
FAST_CFG = EngineConfig(
    burn_in_days=5, warmup_days=20, retrain_every=10, train_window=40,
    gbm_max_iter=60, crossfit_max_iter=30, scale_max_iter=40, min_group_size=60,
)


@pytest.fixture(scope="session")
def fast_cfg() -> EngineConfig:
    return FAST_CFG


@pytest.fixture(scope="session")
def small_sim():
    return simulate(MarketConfig(seed=11, n_days=55, n_issuers=45))


@pytest.fixture(scope="session")
def small_pipeline(small_sim):
    from calibre.inference.pipeline import StreamingPipeline

    return StreamingPipeline(small_sim.data, FAST_CFG).run()
