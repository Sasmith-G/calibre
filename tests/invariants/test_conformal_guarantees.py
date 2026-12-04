"""Empirical proof of the conformal and ACI guarantees the engine relies on."""

import math

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from calibre.inference.conformal import METHODS, MethodState, ScoreBuffer, aci_step, conformal_quantile

LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)


@pytest.mark.parametrize("dist", ["normal", "student_t2", "lognormal"])
@pytest.mark.parametrize("n,alpha", [(19, 0.1), (99, 0.1), (199, 0.05), (500, 0.2)])
def test_split_conformal_finite_sample_coverage(dist, n, alpha):
    """1-a <= P(S_test <= q) <= 1-a + 1/(n+1) for exchangeable scores, any distribution."""
    rng = np.random.default_rng(12345 + n)
    R = 20000
    draw = {
        "normal": lambda size: np.abs(rng.normal(size=size)),
        "student_t2": lambda size: np.abs(rng.standard_t(2, size=size)),  # infinite variance
        "lognormal": lambda size: rng.lognormal(0, 2, size=size),
    }[dist]
    s = draw((R, n + 1))
    cal = np.sort(s[:, :n], axis=1)
    k = math.ceil((n + 1) * (1 - alpha))
    q = cal[:, k - 1]
    cov = float(np.mean(s[:, n] <= q))
    exact = k / (n + 1)  # exact marginal coverage for continuous scores
    se = math.sqrt(exact * (1 - exact) / R)
    assert 1 - alpha - 1e-12 <= exact <= 1 - alpha + 1 / (n + 1) + 1e-12
    assert abs(cov - exact) < 4.5 * se
    # library function agrees with the order statistic
    assert conformal_quantile(cal[0], alpha) == q[0]


def test_unbounded_when_calibration_set_too_small():
    assert conformal_quantile(np.sort(np.arange(5.0)), 0.05) == math.inf  # ceil(6*0.95)=6 > 5
    assert conformal_quantile(np.zeros(0), 0.5) == math.inf
    assert conformal_quantile(np.arange(10.0), 0.0) == math.inf
    assert conformal_quantile(np.arange(10.0), 1.0) == 0.0


def test_float_boundary_does_not_inflate_rank():
    # (n+1)(1-a) = 90 exactly in real arithmetic but 90.00000000000001 in floats
    cal = np.arange(1.0, 100.0)
    assert conformal_quantile(cal, 0.1) == 90.0


def _adversarial_run(gamma, T, B, alpha_nom, seed, mode):
    """Drive MethodState with an adversarial outcome stream; return realised miss rate."""
    rng = np.random.default_rng(seed)
    m = METHODS["calibre"]
    ms = MethodState.initial(m, (1 - alpha_nom,), rng.normal(size=300), np.ones(300),
                             np.zeros(300, dtype=int), 300, 10, n_groups=3)
    misses = 0
    n = 0
    for t in range(T):
        yhat = np.zeros(B)
        sigma = np.ones(B)
        g = np.zeros(B, dtype=int)
        iv = ms.intervals(yhat, sigma, g)
        half = iv.hi[:, 0]
        if mode == "always_outside":  # adversary: place outcome just outside whenever possible
            y = np.where(np.isfinite(half), half + 1e-3, 1e9)
        elif mode == "regime":  # scale flips between calm and violent regimes
            scale = 0.2 if (t // 50) % 2 == 0 else 25.0
            y = rng.standard_t(1.5, B) * scale
        else:  # drifting heavy-tailed
            y = rng.standard_t(2, B) * (1 + t / 50)
        miss = ~((iv.lo[:, 0] <= y) & (y <= iv.hi[:, 0]))
        misses += int(miss.sum())
        n += B
        ms = ms.updated(y - yhat, sigma, g, iv, y, gamma)
    return misses / n, n


@pytest.mark.parametrize("mode", ["always_outside", "regime", "drift"])
@pytest.mark.parametrize("gamma,B", [(0.002, 1), (0.002, 25), (0.01, 5)])
@pytest.mark.parametrize("alpha", [0.1, 0.01])
def test_aci_deterministic_long_run_bound(mode, gamma, B, alpha):
    """Gibbs & Candes (2021), batched: |mean err - a| <= (max(a,1-a) + gamma*B) / (gamma*T_obs)."""
    T = 600
    rate, n = _adversarial_run(gamma, T, B, alpha, seed=sum(map(ord, mode)), mode=mode)
    g = gamma * math.sqrt(alpha * (1 - alpha)) / 0.3  # level-scaled step actually applied
    bound = (max(alpha, 1 - alpha) + g * B) / (g * n)
    assert abs(rate - alpha) <= bound + 1e-12, (rate, bound)


def test_aci_alpha_moves_toward_more_coverage_after_misses():
    a = aci_step(np.array([0.1]), np.array([0.1]), np.array([1.0]), 0.01)
    assert a[0] < 0.1
    a = aci_step(np.array([0.1]), np.array([0.1]), np.array([0.0]), 0.01)
    assert a[0] > 0.1


@settings(max_examples=60, deadline=None)
@given(
    st.integers(0, 10_000),
    st.lists(st.floats(-0.3, 0.3), min_size=3, max_size=3),
    st.sampled_from(list(METHODS)),
)
def test_intervals_nested_and_contain_point_under_any_aci_state(seed, drift, method_name):
    rng = np.random.default_rng(seed)
    m = METHODS[method_name]
    ms = MethodState.initial(m, LEVELS, rng.standard_t(3, 600) * 10, rng.uniform(1, 20, 600),
                             rng.integers(0, 3, 600), 4000, 150, n_groups=3)
    # push each group's working alpha around arbitrarily (incl. <0 and >1)
    alpha = ms.alpha + np.array(drift[: ms.alpha.shape[0]])[:, None]
    ms = MethodState(ms.method, ms.levels, ms.buffer, alpha)
    yhat = rng.normal(200, 50, 200)
    sigma = rng.uniform(1, 30, 200)
    iv = ms.intervals(yhat, sigma, rng.integers(0, 3, 200))
    assert np.all(iv.lo[:, 1:] <= iv.lo[:, :-1] + 1e-9)
    assert np.all(iv.hi[:, 1:] >= iv.hi[:, :-1] - 1e-9)
    assert np.all(iv.lo <= yhat[:, None] + 1e-9) and np.all(yhat[:, None] <= iv.hi + 1e-9)


def test_mondrian_falls_back_to_pooled_for_small_groups():
    scores = np.concatenate([np.full(500, 1.0), np.full(20, 100.0)])
    groups = np.concatenate([np.zeros(500, int), np.ones(20, int)])
    buf = ScoreBuffer.from_scores(scores, groups, 4000, min_group_size=150)
    assert buf.sorted_for(1, mondrian=True) is buf.sorted_for(99, mondrian=True)  # pooled
    assert buf.sorted_for(0, mondrian=True).max() == 1.0  # own group (n=500)


def test_hierarchical_mondrian_falls_back_cell_then_parent_then_pooled():
    # cells 0,1 share parent 100; cell 2 has parent 101
    parents = ((0, 100), (1, 100), (2, 101))
    scores = np.concatenate([np.full(40, 1.0), np.full(40, 2.0), np.full(300, 5.0)])
    groups = np.concatenate([np.zeros(40, int), np.ones(40, int), np.full(300, 2)])
    buf = ScoreBuffer.from_scores(scores, groups, 4000, min_group_size=60, parents=parents)
    assert buf.n(100) == 80 and buf.n(101) == 300  # scores filed under their parent too
    assert buf.sorted_for(0, mondrian=True).shape[0] == 80  # cell too small -> parent
    assert buf.sorted_for(2, mondrian=True).max() == 5.0  # own cell (n=300)
    assert buf.sorted_for(7, mondrian=True) is buf.sorted_pooled  # unknown -> pooled
    m = METHODS["calibre"]
    ms = MethodState.initial(m, LEVELS, scores, np.ones_like(scores), groups, 4000, 60, n_groups=3, parents=parents)
    iv = ms.intervals(np.zeros(1), np.ones(1), np.array([0]))
    # 99% needs n >= 99: the 80-score parent cannot certify it -> pooled (380) is used, still finite
    assert np.isfinite(iv.hi[0, -1])


def test_incremental_sorted_cache_equals_fresh_rebuild():
    """Appends reuse sorted arrays of untouched groups; the result must be
    identical to building the buffer from scratch."""
    rng = np.random.default_rng(5)
    parents = tuple((g, 100 + g // 3) for g in range(12))
    buf = ScoreBuffer.from_scores(rng.exponential(size=500), rng.integers(0, 12, 500), 300, 20, parents)
    for _ in range(60):
        k = int(rng.integers(1, 4))
        buf = buf.appended(rng.exponential(size=k), rng.integers(0, 12, k))
    fresh = ScoreBuffer(buf.capacity, buf.min_group_size, buf.pooled.copy(),
                        tuple((g, a.copy()) for g, a in buf.groups), parents)
    assert np.array_equal(buf.sorted_pooled, fresh.sorted_pooled)
    for g in list(range(12)) + [100, 101, 102, 103]:
        assert np.array_equal(buf.sorted_for(g, True), fresh.sorted_for(g, True))
        for chain_a, chain_b in zip(buf.chain_for(g, True), fresh.chain_for(g, True)):
            assert np.array_equal(chain_a, chain_b)


def test_score_buffer_is_fifo_and_capacity_bounded():
    buf = ScoreBuffer.from_scores(np.arange(10.0), np.zeros(10, int), capacity=6, min_group_size=1)
    assert buf.n() == 6 and buf.pooled.tolist() == [4, 5, 6, 7, 8, 9]
    buf2 = buf.appended([100.0, np.nan, np.inf], [0, 0, 0])  # non-finite scores are dropped
    assert buf2.pooled.tolist() == [5, 6, 7, 8, 9, 100]
    assert buf.pooled.tolist() == [4, 5, 6, 7, 8, 9]  # immutability: old object unchanged
    with pytest.raises(ValueError):
        buf.pooled[0] = 0.0


def test_conformal_pvalues_are_super_uniform():
    rng = np.random.default_rng(3)
    R, n = 3000, 200
    ps = []
    for _ in range(R // 100):
        cal = rng.exponential(size=n)
        buf = ScoreBuffer.from_scores(cal, np.zeros(n, int), 10_000, 1)
        ps.append(buf.p_values(rng.exponential(size=100), np.zeros(100, int), mondrian=False))
    p = np.concatenate(ps)
    for t in (0.01, 0.05, 0.1, 0.5):
        assert np.mean(p <= t) <= t + 3.5 * math.sqrt(t * (1 - t) / p.size)
