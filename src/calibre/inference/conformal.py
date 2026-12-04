"""Conformal calibration: split / normalised / Mondrian conformal + ACI.

Guarantees (and their assumptions), which the test-suite checks:

* **Split conformal** (Vovk; Lei et al. 2018). With n exchangeable calibration
  scores and q = the ceil((n+1)(1-a))-th smallest score, a new exchangeable
  point satisfies  1-a <= P(score <= q) <= 1-a + 1/(n+1). If
  ceil((n+1)(1-a)) > n the only valid answer is an *unbounded* interval, and
  we return one rather than silently under-covering.
* **Normalised scores** |y - yhat| / sigma(x) keep the guarantee (sigma is
  fitted on other data) while making widths adaptive to difficulty.
* **Mondrian** (group-conditional) calibration gives the guarantee *within*
  each liquidity bucket - an illiquid bond gets illiquid-calibrated width.
  Groups smaller than ``min_group_size`` fall back to the pooled buffer.
* **Adaptive Conformal Inference** (Gibbs & Candes 2021). Markets are not
  exchangeable, so the working level is updated online,
  a_{t+1} = a_t + gamma (a - err_t), which yields the *deterministic* bound
  |(1/T) sum err_t - a| <= (max(a_1, 1-a_1) + gamma) / (gamma T)
  for ANY sequence of outcomes, adversarial included. With Mondrian
  calibration we run one ACI recursion *per group*, so the bound holds within
  every liquidity bucket separately (T = number of updates that group saw).
  The step is per observation; outcomes arriving in a batch (a business day in
  the backtest) move alpha by gamma * sum_i (a - err_i). The proof carries over
  with the range of alpha widened to [-gamma*B, 1 + gamma*B] for batch size B:
  |(1/T) sum err_t - a| <= (max(a_1, 1-a_1) + gamma*B) / (gamma T).

Everything here is immutable: an update returns a new object, so a reader
holding a reference always sees one consistent calibration state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import norm

__all__ = [
    "conformal_quantile",
    "ScoreBuffer",
    "IntervalMethod",
    "METHODS",
    "PRIMARY_METHOD",
    "MethodState",
    "IntervalSet",
    "aci_step",
]


def conformal_quantile(sorted_scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-valid (1 - alpha) quantile of exchangeable scores."""
    n = sorted_scores.shape[0]
    if alpha >= 1.0:
        return 0.0  # empty-set limit: degenerate interval at the point estimate
    if alpha <= 0.0 or n == 0:
        return math.inf
    k = math.ceil((n + 1) * (1.0 - alpha) - 1e-9)
    if k > n:
        return math.inf
    return float(sorted_scores[max(k, 1) - 1])


@dataclass(frozen=True)
class ScoreBuffer:
    """FIFO buffers of calibration scores, pooled and per group (immutable).

    ``parents`` optionally maps a group id to a coarser parent group id; every
    score is then also filed under its parent, and look-ups fall back
    group -> parent -> pooled (hierarchical Mondrian).
    """

    capacity: int
    min_group_size: int
    pooled: np.ndarray = field(default_factory=lambda: np.zeros(0))
    groups: tuple[tuple[int, np.ndarray], ...] = ()
    parents: tuple[tuple[int, int], ...] = ()
    # Sorted copies carried over from the predecessor for groups an append did not
    # touch, so one new print re-sorts 3 buffers (cell, band, pooled), not all 17.
    _reuse: dict | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        reuse = self._reuse or {}
        object.__setattr__(self, "_sorted_pooled", reuse["pooled"] if "pooled" in reuse else np.sort(self.pooled))
        sg = {g: (reuse[g] if g in reuse else np.sort(a)) for g, a in self.groups}
        object.__setattr__(self, "_sorted_groups", sg)
        object.__setattr__(self, "_group_raw", dict(self.groups))
        object.__setattr__(self, "_parent", dict(self.parents))
        object.__setattr__(self, "_reuse", None)  # do not retain references past construction
        for a in (self.pooled, *(a for _, a in self.groups), self._sorted_pooled, *sg.values()):
            a.setflags(write=False)

    @classmethod
    def from_scores(cls, scores, groups, capacity: int, min_group_size: int, parents=()) -> "ScoreBuffer":
        return cls(capacity, min_group_size, parents=tuple(parents)).appended(scores, groups)

    def n(self, group: int | None = None) -> int:
        if group is None:
            return int(self.pooled.shape[0])
        return int(self._group_raw.get(group, np.zeros(0)).shape[0])

    @property
    def sorted_pooled(self) -> np.ndarray:
        return self._sorted_pooled

    def _chain_ids(self, group: int) -> list[int]:
        ids = [group]
        if group in self._parent:
            ids.append(self._parent[group])
        return ids

    def chain_for(self, group: int, mondrian: bool) -> list[np.ndarray]:
        """Sorted score arrays to try, most specific first; pooled always last."""
        out = []
        if mondrian:
            for gid in self._chain_ids(group):
                a = self._sorted_groups.get(gid)
                if a is not None and a.shape[0] >= self.min_group_size:
                    out.append(a)
        out.append(self._sorted_pooled)
        return out

    def sorted_for(self, group: int, mondrian: bool) -> np.ndarray:
        return self.chain_for(group, mondrian)[0]

    def raw_for(self, group: int, mondrian: bool) -> np.ndarray:
        if mondrian:
            for gid in self._chain_ids(group):
                a = self._group_raw.get(gid)
                if a is not None and a.shape[0] >= self.min_group_size:
                    return a
        return self.pooled

    def appended(self, scores, groups) -> "ScoreBuffer":
        scores = np.asarray(scores, dtype=np.float64)
        groups = np.asarray(groups, dtype=np.int64)
        keep = np.isfinite(scores)
        scores, groups = scores[keep], groups[keep]
        pooled = np.concatenate([self.pooled, scores])[-self.capacity :]
        gd = {g: a for g, a in self.groups}
        touched: set[int] = set()
        for g in np.unique(groups):
            sel = scores[groups == g]
            for gid in self._chain_ids(int(g)):  # file under the cell and its parent
                gd[gid] = np.concatenate([gd.get(gid, np.zeros(0)), sel])[-self.capacity :]
                touched.add(gid)
        reuse = {g: a for g, a in self._sorted_groups.items() if g not in touched}
        if scores.shape[0] == 0:
            reuse["pooled"] = self._sorted_pooled
        # untouched raw arrays are already read-only and never mutated: share them
        return ScoreBuffer(self.capacity, self.min_group_size, pooled.copy(),
                           tuple(sorted((g, a.copy() if g in touched else a) for g, a in gd.items())),
                           self.parents, _reuse=reuse)

    def p_values(self, scores: np.ndarray, groups: np.ndarray, mondrian: bool) -> np.ndarray:
        """Conformal p-values (#{s_i >= s} + 1) / (n + 1); super-uniform under exchangeability."""
        out = np.empty(scores.shape[0])
        for g in np.unique(groups):
            m = groups == g
            ref = self.sorted_for(int(g), mondrian)
            n = ref.shape[0]
            ge = n - np.searchsorted(ref, scores[m], side="left")
            out[m] = (ge + 1.0) / (n + 1.0)
        return out


@dataclass(frozen=True)
class IntervalMethod:
    name: str
    normalized: bool
    mondrian: bool
    aci: bool
    gaussian: bool = False
    description: str = ""
    gamma: float | None = None  # ACI step override (None = engine config)


METHODS: dict[str, IntervalMethod] = {
    m.name: m
    for m in [
        IntervalMethod("gaussian", True, False, False, True,
                       "Parametric baseline: yhat +/- z * sd of normalised residuals (no conformal)"),
        IntervalMethod("split_abs", False, False, False, description="Split conformal, absolute scores (constant width)"),
        IntervalMethod("split_norm", True, False, False, description="Split conformal, normalised scores"),
        IntervalMethod("mondrian_norm", True, True, False,
                       description="Normalised scores, liquidity-bucket (Mondrian) calibration"),
        IntervalMethod("calibre", True, True, True,
                       description="Normalised Mondrian conformal + Adaptive Conformal Inference (production)"),
    ]
}
PRIMARY_METHOD = "calibre"


@dataclass(frozen=True)
class IntervalSet:
    lo: np.ndarray  # (n, L) spread bp
    hi: np.ndarray  # (n, L)
    q: np.ndarray  # (n, L) score quantile used

    def take(self, idx) -> "IntervalSet":
        return IntervalSet(self.lo[idx], self.hi[idx], self.q[idx])


def aci_step(alpha: np.ndarray, nominal: np.ndarray, err: np.ndarray, gamma: float) -> np.ndarray:
    return alpha + gamma * (nominal - err)


@dataclass(frozen=True)
class MethodState:
    """Calibration state of one interval method (immutable)."""

    method: IntervalMethod
    levels: tuple[float, ...]
    buffer: ScoreBuffer
    alpha: np.ndarray  # (G, L) working miscoverage level per ACI group and nominal level
    n_updates: int = 0

    @property
    def nominal_alpha(self) -> np.ndarray:
        return 1.0 - np.asarray(self.levels)

    def level_gamma(self, gamma: float) -> np.ndarray:
        """Per-level step gamma_j = gamma * sqrt(a_j (1 - a_j)) / 0.3 (gamma is quoted at the
        90% level). Miss indicators at level j are Bernoulli(a_j); scaling the step by
        their standard deviation stops a few clustered misses from driving a 99%
        tracker below zero (= unbounded intervals) while the 50% tracker still
        adapts. Each level keeps its own deterministic ACI bound with its own gamma_j."""
        a = self.nominal_alpha
        return gamma * np.sqrt(a * (1.0 - a)) / 0.3

    def aci_group(self, groups: np.ndarray) -> np.ndarray:
        return groups if self.method.mondrian else np.zeros_like(groups)

    @classmethod
    def initial(cls, method: IntervalMethod, levels, residuals, sigma, groups, capacity, min_group,
                n_groups: int, parents=()) -> "MethodState":
        scores = cls._scores_static(method, residuals, sigma)
        buf = ScoreBuffer.from_scores(scores, groups, capacity, min_group, parents)
        G = n_groups if method.mondrian else 1
        alpha = np.tile(1.0 - np.asarray(levels, dtype=np.float64), (G, 1))
        return cls(method, tuple(levels), buf, alpha)

    @staticmethod
    def _scores_static(method: IntervalMethod, residuals, sigma) -> np.ndarray:
        r = np.asarray(residuals, dtype=np.float64)
        s = np.asarray(sigma, dtype=np.float64) if method.normalized else 1.0
        return (r / s) if method.gaussian else np.abs(r) / s

    def scores(self, residuals, sigma) -> np.ndarray:
        return self._scores_static(self.method, residuals, sigma)

    def intervals(self, yhat: np.ndarray, sigma: np.ndarray, groups: np.ndarray) -> IntervalSet:
        n, L = yhat.shape[0], len(self.levels)
        q = np.empty((n, L))
        for g in np.unique(groups):
            m = groups == g
            alpha = self.alpha[self.aci_group(np.array([g]))[0]] if self.method.aci else self.nominal_alpha
            if self.method.gaussian:
                raw = self.buffer.raw_for(int(g), self.method.mondrian)
                sd = float(np.std(raw)) if raw.shape[0] > 1 else math.inf
                qs = [sd * float(norm.ppf(1 - a / 2)) if 0 < a < 1 else (math.inf if a <= 0 else 0.0) for a in alpha]
            else:
                chain = self.buffer.chain_for(int(g), self.method.mondrian)
                qs = []
                for a in alpha:
                    # Hierarchical fallback per level: a group with n scores cannot
                    # certify a level with a < 1/(n+1); walk cell -> parent -> pooled
                    # (each valid, progressively more marginal) instead of returning an
                    # unbounded interval. Only a <= 0 - where ACI theory demands the
                    # full line - stays unbounded.
                    qv = math.inf
                    for ref in chain:
                        qv = conformal_quantile(ref, float(a))
                        if not math.isinf(qv) or a <= 0:
                            break
                    qs.append(qv)
            q[m] = np.maximum.accumulate(np.array(qs))  # nesting: wider level never narrower
        scale = sigma[:, None] if self.method.normalized else np.ones((n, 1))
        with np.errstate(invalid="ignore"):
            half = np.where(np.isinf(q), np.inf, q * scale)
        return IntervalSet(lo=yhat[:, None] - half, hi=yhat[:, None] + half, q=q)

    def updated(self, residuals, sigma, groups, intervals: IntervalSet, y: np.ndarray, gamma: float) -> "MethodState":
        """Fold in realised outcomes: append scores, then one ACI step on the
        batch's average miscoverage (one step per batch = per day in backtest,
        per print in the live service)."""
        if np.asarray(y).shape[0] == 0:
            return self
        buf = self.buffer.appended(self.scores(residuals, sigma), groups)
        alpha = self.alpha
        if self.method.aci:
            alpha = self.alpha.copy()
            miss = ~((intervals.lo <= y[:, None]) & (y[:, None] <= intervals.hi))
            ag = self.aci_group(np.asarray(groups))
            for g in np.unique(ag):
                # gamma is a *per-observation* step: a batch of n_g outcomes moves alpha
                # by gamma * sum_i (a - err_i), exactly as n_g sequential ACI steps would
                # if the interval had been held fixed for the batch.
                alpha[g] = aci_step(alpha[g], self.nominal_alpha, miss[ag == g].mean(axis=0),
                                    self.level_gamma(gamma) * float((ag == g).sum()))
        return MethodState(self.method, self.levels, buf, alpha, self.n_updates + 1)
