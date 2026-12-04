"""Point and scale models over matrix residuals.

* Target is the residual ``y - matrix``: gradient-boosted trees cannot
  extrapolate, so we let the linear matrix carry the market *level* (which can
  move far outside the training range in a crisis) and let the trees learn the
  bounded, structured *deviation* (stale-print carry, issuer effects, rating
  drift, liquidity).
* Point model: L1 loss (conditional median) - robust to heavy-tailed noise and
  any prints the filter misses.
* Scale model sigma(x) ~ E|y - yhat| for *normalised* conformal scores. It is
  trained on cross-fitted (out-of-fold) residuals with folds made of whole
  alternating weeks: in-sample residuals of a boosted model are optimistic,
  and random row folds would leak same-bond / same-day information.
  The cross-fit models are lighter than the deployed one: sigma(x) only has to
  rank difficulty; split conformal calibration fixes the absolute level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from .config import EngineConfig
from .state import CATEGORICAL, FEATURES

__all__ = ["PointScaleModel", "train_point_scale"]

_CAT_MASK = np.array([f in CATEGORICAL for f in FEATURES])


def _point(cfg: EngineConfig, light: bool = False) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="absolute_error",
        learning_rate=cfg.crossfit_learning_rate if light else cfg.gbm_learning_rate,
        max_iter=cfg.crossfit_max_iter if light else cfg.gbm_max_iter,
        max_leaf_nodes=cfg.gbm_max_leaf_nodes, min_samples_leaf=cfg.gbm_min_samples_leaf,
        l2_regularization=cfg.gbm_l2, categorical_features=_CAT_MASK, early_stopping=False,
        random_state=cfg.seed,
    )


def _scale(cfg: EngineConfig) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="gamma", learning_rate=0.06, max_iter=cfg.scale_max_iter, max_leaf_nodes=15,
        min_samples_leaf=60, l2_regularization=1.0, categorical_features=_CAT_MASK,
        early_stopping=False, random_state=cfg.seed,
    )


@dataclass(frozen=True)
class PointScaleModel:
    point: HistGradientBoostingRegressor
    scale: HistGradientBoostingRegressor
    scale_floor: float
    n_train: int
    oof_mae: float

    def predict(self, X: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(point spread bp, sigma bp) for feature rows."""
        if X.shape[0] == 0:
            return np.zeros(0), np.zeros(0)
        yhat = matrix + self.point.predict(X)
        sigma = np.maximum(self.scale.predict(X), self.scale_floor)
        return yhat, sigma


def train_point_scale(X: np.ndarray, resid: np.ndarray, ordinals: np.ndarray, cfg: EngineConfig) -> PointScaleModel:
    if X.shape[0] < 200:
        raise ValueError(f"need >= 200 training rows, got {X.shape[0]}")
    week = (ordinals // 5) % 2
    oof = np.empty_like(resid)
    for f in (0, 1):
        tr, te = week != f, week == f
        if tr.sum() < 100 or te.sum() == 0:  # degenerate split: fall back to halves
            half = np.arange(resid.shape[0]) >= resid.shape[0] // 2
            tr, te = (half != bool(f)), (half == bool(f))
        m = _point(cfg, light=True).fit(X[tr], resid[tr])
        oof[te] = resid[te] - m.predict(X[te])
    abs_oof = np.abs(oof)
    floor = float(max(1.0, np.quantile(abs_oof, 0.05)))
    scale = _scale(cfg).fit(X, abs_oof + 0.5)
    point = _point(cfg).fit(X, resid)
    return PointScaleModel(point=point, scale=scale, scale_floor=floor, n_train=int(X.shape[0]),
                           oof_mae=float(abs_oof.mean()))
