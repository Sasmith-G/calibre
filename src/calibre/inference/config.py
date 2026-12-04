"""Engine hyper-parameters in one immutable, documented object."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["EngineConfig"]


@dataclass(frozen=True)
class EngineConfig:
    # --- matrix baseline -----------------------------------------------------
    matrix_window: int = 15  # business days of prints in each daily fit
    matrix_halflife: float = 5.0  # recency half-life (business days)
    matrix_lam_prior: float = 2.0  # ridge strength toward yesterday's grid
    matrix_lam_smooth: float = 4.0  # fused penalty across adjacent notches
    retail_size_cr: float = 1.0  # prints below this size are "retail"
    retail_weight: float = 0.4  # down-weight noisier retail prints

    # --- as-of state -----------------------------------------------------------
    issuer_halflife: float = 30.0
    count_halflife: float = 20.0
    peer_shrinkage: float = 2.0  # empirical-Bayes pseudo-count for issuer effects

    # --- fat-finger filter -----------------------------------------------------
    clean_k: float = 8.0  # reject |adjusted residual| > k * robust band scale ...
    clean_floor_bp: float = 60.0  # ... and above this absolute floor
    clean_scale_alpha: float = 0.02  # EWMA weight of the band scale tracker
    clean_min_sector_prints: int = 3  # prints needed to estimate today's sector move
    clean_stale_tau: float = 20.0  # threshold grows as sqrt(1 + age / tau)
    clean_never_age: float = 60.0  # age assumed for a bond with no clean print yet
    clean_confirm_bp: float = 15.0  # agreement tolerance for print confirmation
    clean_confirm_days: int = 10

    # --- liquidity buckets (business days since last clean print) ------------
    liquid_max_age: int = 5
    semi_max_age: int = 30

    # --- training --------------------------------------------------------------
    burn_in_days: int = 10  # matrix spin-up; rows excluded from training
    warmup_days: int = 40  # first model trained at the end of this day
    retrain_every: int = 20
    train_window: int = 120
    calib_frac: float = 0.25  # most recent share of the window held out for conformal
    gbm_max_iter: int = 250
    gbm_learning_rate: float = 0.07
    gbm_max_leaf_nodes: int = 31
    gbm_min_samples_leaf: int = 30
    gbm_l2: float = 1.0
    crossfit_max_iter: int = 100  # out-of-fold models feeding the scale model
    crossfit_learning_rate: float = 0.12
    scale_max_iter: int = 150
    seed: int = 0

    # --- conformal ---------------------------------------------------------------
    levels: tuple[float, ...] = (0.5, 0.8, 0.9, 0.95, 0.99)
    min_group_size: int = 50  # validated on tuning seeds: see benchmarks/results/validate_conditional_min*.json
    calib_capacity: int = 4000  # sliding window of most recent scores (pooled)
    aci_gamma: float = 0.002  # per-observation ACI step (backtest batches by day; service per print)

    def __post_init__(self) -> None:
        if not all(0.0 < lv < 1.0 for lv in self.levels):
            raise ValueError("levels must lie in (0, 1)")
        if list(self.levels) != sorted(set(self.levels)):
            raise ValueError("levels must be strictly increasing")
        if not 0.05 <= self.calib_frac <= 0.6:
            raise ValueError("calib_frac must be within [0.05, 0.6]")
        if self.warmup_days <= self.burn_in_days:
            raise ValueError("warmup_days must exceed burn_in_days")
