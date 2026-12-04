# CALIBRE: Benchmarks and Empirical Results

Every number in this document comes from a committed result file under `benchmarks/results/`, or from a re-runnable command. Nothing is estimated by hand. Where a number is an extrapolation, it says so.

## 0. Protocol

| Item | Value |
|---|---|
| Statistical evaluation | Linux container (`calibre:1.0.0`, Python 3.11.9, numpy 2.1.3, scipy 1.14.1, scikit-learn 1.5.2), WSL2 kernel, 16 logical CPUs (AMD Ryzen 7 5700U laptop) |
| Market per run | 250 business days, 140 issuers, ~490 bonds, 6k–29k prints depending on scenario |
| Seeds | **Tuning: 1–3.** Used for the ACI step γ (§4) and the calibration-cell threshold (§3). **Development hold-out: 101–103.** Exposed the BBB flaw (§3), so it is no longer a clean hold-out. **Final hold-out: 201–203.** Used once, for every number in §1–§2. |
| Scored population | Prints predicted walk-forward (after the first snapshot), restricted to *genuine* prints according to simulator truth, so that the engine's own filter cannot select which prints are easy to cover |
| Reproduce | `make evaluate` (seeds 101–103) or `docker run --rm calibre:1.0.0 evaluate --scenario <s> --seed 201,202,203`, then `python benchmarks/aggregate_matrix.py <dir>` |

## 1. Final hold-out: 8 scenarios × seeds 201–203 (24 runs, all invariants pass)

Source: `benchmarks/results/matrix_summary.json`.

| Scenario | MAE vs latent fair value, bp (CALIBRE / carry-forward / matrix) | Coverage at 50 / 80 / 90 / 95 / 99% | SD of cov@90 across seeds | Median 90% width (bp) | Illiquid cov@90 |
|---|---|---|---|---|---|
| base | **5.51** / 7.55 / 15.63 | 0.499 / 0.799 / 0.899 / 0.950 / 0.990 | 0.0001 | 37.7 | 0.898 |
| sector_shock (IL&FS-style) | **6.37** / 8.22 / 16.61 | 0.499 / 0.798 / 0.899 / 0.949 / 0.990 | 0.0004 | 38.0 | 0.900 |
| rate_shock (control) | **5.50** / 7.54 / 15.63 | 0.498 / 0.799 / 0.899 / 0.950 / 0.990 | 0.0001 | 37.7 | 0.896 |
| fat_tails (t₂.₅) | **5.04** / 6.06 / 15.63 | 0.498 / 0.798 / 0.898 / 0.947 / 0.988 | 0.0004 | 30.2 | 0.907 |
| contaminated (3% bad prints) | **5.65** / 7.92 / 15.66 | 0.501 / 0.801 / 0.902 / 0.953 / 0.992 | 0.0009 | 38.3 | 0.913 |
| sparse (¼ liquidity) | **8.28** / 9.94 / 16.99 | 0.499 / 0.799 / 0.900 / 0.949 / 0.991 | 0.0007 | 45.2 | 0.892 |
| new_issuers | **5.88** / 7.73 / 16.23 | 0.497 / 0.798 / 0.899 / 0.949 / 0.989 | 0.0008 | 38.8 | 0.895 |
| combined_stress | **7.83** / 9.56 / 17.42 | 0.499 / 0.800 / 0.900 / 0.950 / 0.990 | 0.0006 | 37.9 | 0.908 |

How to read it:
- **Coverage** is on target at every level in every scenario: the 90% level ranges 0.898–0.902.
- The **illiquid bucket**, the brief's target population, has 90% coverage of 0.892–0.913.
- **`rate_shock` is a control.** Credit spreads are generated independently of the sovereign curve, so a +125bp curve shift should leave spread inference untouched. It does: curve-fit RMSE is 0.19bp in both base and rate_shock, and MAE is identical to 2 decimals. Prices move; spreads, correctly, do not.

### Accuracy for bonds that do not trade

These are daily valuations of every live bond against simulator fair value. Mean absolute error in bp, averaged over seeds 201–203.

| Scenario | Illiquid bucket (CALIBRE / carry / matrix) | Never-traded bonds (CALIBRE / matrix) | Bonds never traded per run |
|---|---|---|---|
| base | **15.92** / 19.74 / 32.32 | **23.95** / 38.36 | 11.3 |
| sector_shock | **18.25** / 22.21 / 32.55 | **22.40** / 33.66 | 13.7 |
| new_issuers | **20.62** / 23.43 / 32.17 | **25.03** / 36.25 | 25.7 |
| sparse | **23.31** / 25.95 / 33.92 | **28.13** / 37.18 | 90.3 |
| combined_stress | **21.47** / 25.76 / 33.40 | **24.92** / 34.55 | 46.0 |

## 2. Why each layer exists (ablations on the same hold-out runs)

**Parametric vs conformal (base, seeds 201–203).**

| Method | Coverage at 50 / 80 / 90 / 95 / 99% | Interval score @90 (lower is better) |
|---|---|---|
| Gaussian ŷ ± z·sd | 0.574 / 0.839 / 0.909 / 0.943 / **0.977** | 59.1 |
| Split conformal, absolute scores | ≈ nominal | 62.9 (constant width: median 39.7bp vs 37.7bp) |
| **CALIBRE** | 0.499 / 0.799 / 0.899 / 0.950 / 0.990 | 59.0 |

The Gaussian baseline over-covers at the centre and under-covers the tail, because the noise is heavy-tailed. Normalised scores beat constant width on interval score in every scenario. For example, in sector_shock the 90% interval score is 68.8 for CALIBRE against 74.5 for absolute scores.

**ACI through a regime break: coverage at 90%, seeds 201–203.**

| Window | sector_shock: CALIBRE / no ACI / Gaussian | combined_stress: CALIBRE / no ACI / Gaussian |
|---|---|---|
| pre-event | 0.898 / 0.898 / 0.909 | 0.902 / 0.902 / 0.926 |
| **event window** | **0.902** / 0.889 / 0.947 | **0.881** / 0.875 / 0.945 |
| post-event | 0.898 / 0.896 / 0.910 | 0.904 / 0.899 / 0.918 |

During the event, ACI brings sector-shock coverage back to nominal. In combined stress (a shock, fat tails, contamination and half liquidity at once), the event window is still 1.9pp short: ACI corrects at a long-run rate and does not act instantly. That is the price of the small step γ chosen in §4.

**Conformal p-values:** the KS distance from uniform is 0.011–0.017 across scenarios, so calibration holds across the whole predictive distribution, not only at the five reported levels.

## 3. Conditional coverage by rating band: a flaw found, fixed and still partly open

Calibration was first grouped by liquidity bucket only (v1). The development hold-out (seeds 101–103, `matrix_summary_v1_liquidity_mondrian_seeds101-103.json`) showed overall coverage on target, but BBB 90% coverage of **0.74–0.83** while AAA/AA+ sat at 0.90–0.91. Marginal coverage was hiding a group that was being under-covered.

v2 makes calibration hierarchical over rating band × liquidity: each level uses the most specific group able to certify it (cell, then band, then pooled), with one ACI tracker per cell. The decision was validated on tuning seeds 1–3 (`validate_conditional_min150.json` vs `…min50.json`): BBB weighted coverage went from 0.863 to 0.880 with the minimum group size lowered from 150 to 50, other bands unchanged.

Final hold-out (seeds 201–203), 90% coverage by rating band:

| Scenario | AAA/AA+ | AA/AA- | A | BBB |
|---|---|---|---|---|
| base | 0.899 | 0.899 | 0.901 | 0.865 |
| sector_shock | 0.899 | 0.899 | 0.900 | 0.859 |
| fat_tails | 0.899 | 0.896 | 0.900 | 0.842 |
| contaminated | 0.901 | 0.902 | 0.908 | 0.846 |
| sparse | 0.899 | 0.901 | 0.907 | 0.741 |
| new_issuers | 0.898 | 0.899 | 0.900 | 0.830 |
| combined_stress | 0.899 | 0.901 | 0.904 | 0.839 |

**Residual gap, diagnosed.** BBB is under 2% of prints (66–381 per run on tuning seeds). On tuning seeds (`benchmarks/diagnose_bbb_migration.py`, output in `results/diagnose_bbb_migration.txt`), stable BBB bonds cover **0.91–0.95**, while bonds with a recent rating migration cover about **0.73**. Newly downgraded names are rare (70–105 prints per run), so neither the scale model nor the per-cell ACI sees enough of them to learn. Remedies (not implemented): a migration-aware calibration dimension with an informative prior, or a σ̂ model trained with up-weighted transition events. This is listed as a known limitation in DEFENSE.md.

## 4. ACI step size (tuning seeds 1–3; `tune_aci.json`)

| γ (per observation, 90% level) | cov@90 | event-window cov@90 | worst event deviation | rows with any unbounded level |
|---|---|---|---|---|
| 0 (no ACI) | 0.8938 | 0.8738 | 5.92pp | 0 |
| 0.0005 | 0.8983 | 0.8893 | 4.29pp | 0 |
| 0.001 | 0.8989 | 0.8935 | 3.42pp | 236 |
| **0.002 (chosen)** | 0.8994 | 0.8967 | 2.11pp | 227 |
| 0.005 | 0.8998 | 0.8988 | 0.97pp | 774 |
| 0.01 | 0.9000 | 0.8996 | 0.72pp | 1080 |

Steps are level-scaled, γⱼ ∝ √(αⱼ(1−αⱼ)), which cut unbounded rows about 4× relative to unscaled steps at the same γ. γ = 0.002 sits at the knee of the curve. On the final hold-out, unbounded intervals occur only in sector_shock (28 rows per run on average, about 0.1% of predictions) and in no other scenario.

## 5. Print filter (final hold-out, mean over seeds)

| Scenario | Recall on corrupted prints | Precision | Genuine prints rejected |
|---|---|---|---|
| base | 0.829 | 0.748 | 0.1% |
| contaminated (3%) | 0.837 | 0.937 | 0.2% |
| sector_shock | 0.788 | 0.618 | 0.2% |
| combined_stress | 0.844 | 0.824 | 0.4% |

Missed corruptions are mostly small price errors on long-duration bonds, which the L1 point model and the conformal tails absorb. The first version of the filter had precision 0.23 under the sector shock; see AI_AUDIT.md #1.

## 6. Pricing core and serving performance

Host Windows Python 3.11.9, 16 logical CPUs, laptop CPU. The serving path runs with OpenMP pinned to 1 thread, which is the production configuration. Source: `bench_engine_run1..4.json`, summarised (median and min–max) in `bench_engine_summary.json`.

**Methodology note.** This laptop slowed measurably over the session: the same final code ran the kernels at 33k solves/s early on and 21–26k late. A before/after comparison taken from runs at different times is therefore not trustworthy. The table below is **paired**: the pre-optimisation commit `ab67ae0` (checked out in a git worktree) and the final code were run interleaved (before → after → before) under the same conditions. Source: `paired_before_run1..2.json` against the final runs.

**Serving-path optimisation (paired; medians).**

| Metric | Before (`ab67ae0`) | After (final) | Change |
|---|---|---|---|
| Single valuation, in-process, p50 | 29.9 ms | **2.87 ms** | 10.4× faster |
| Single valuation, p99 | 49.8 ms | **6.97 ms** | 7.1× faster |
| Universe summary (all ~490 bonds), p50 | 39.7 ms | **5.07 ms** | 7.8× faster |
| Full-universe detailed batch | 527 valuations/s | **1,092 valuations/s** | 2.1× higher |
| Trade ingest (score, screen, update), p50 | 28.1 ms | **10.8 ms** | 2.6× faster |
| HTTP GET valuation, sequential, p50 | 34.1 ms | **7.6 ms** | 4.5× faster |
| HTTP, 4 concurrent clients | 21.9 rps | **85.4 rps** | 3.9× higher |
| HTTP, 16 concurrent clients | 20.3 rps | **96.4 rps** | 4.7× higher |
| HTTP, 16 clients, p50 / p99 | 740 / 923 ms | **125 / 228 ms** | 5.9× / 4.0× faster |

What changed (AI_AUDIT.md #9):
- a per-state memo of universe-wide predictions, safe because published states are immutable
- one-row GBM inference with OpenMP pinned to 1 thread (HistGB opened a parallel region per tree)
- precomputed metadata, memoised as-of ratings and vectorised applicability checks

Throughput still saturates around 95 rps because the request path is Python-bound under the GIL; see SUBMISSION.md §7 for the scaling plan.

**Pricing kernels (final code; median of 4 runs, range in brackets).**

| Kernel | 1k rows | 10k rows | 100k rows |
|---|---|---|---|
| Z-spread from price (solves/s) | 57.8k [50.1k–67.7k] | 36.3k [33.5k–42.0k] | 23.2k [21.3k–25.8k] |
| YTM from price (solves/s) | 50.5k [37.7k–66.7k] | 34.1k [29.0k–35.9k] | 22.7k [21.7k–24.0k] |

- Newton converges in 7 iterations for every row; 100% of rows converge.
- Maximum round-trip error (spread → price → spread) is **2.5×10⁻⁶ bp**.
- Vectorised against a scalar per-bond loop: **27× faster** [24–28×] at 1k rows.

**A measured trade-off.** Bitwise batch invariance (AI_AUDIT.md #8) replaced numpy's pairwise row sums with left-to-right sums. Under paired conditions this costs about **30% of kernel throughput** at 100k rows (33.4k → 23.2k solves/s). I accept that cost: kernels are not the serving bottleneck, and a bond's valuation must not depend on what it happens to be batched with.

**Other measured costs (final code, medians).**

| Operation | Time |
|---|---|
| NSS curve fit, warm start | 20 ms p50 per day |
| NSS curve fit, cold 6-start | 285 ms |
| Engine build (full 250-day walk-forward with 11 retrains, all 5 interval methods) | 95 s |
| Blocking retrain (production method only) | 4.0 s |

## 7. End-to-end timings

| Step | Measured |
|---|---|
| `docker build`, cold, this machine | 269s in total: **197s** dependency download and install (~110MB of wheels at ~0.56MB/s from PyPI on this connection), 22s base-image resolution, 30s image export, a few seconds for the remaining steps. This first build also built the test stage (+11s) before the stage reorder. |
| `docker build`, dependency layer cached | 6–8s |
| `docker run --rm calibre:1.0.0` (demo: simulate, walk forward 250 days, score, invariants) | **45s** (early in the session) and **76s** (final image, laptop in its slower state), exit 0 both times |
| Full test suite in the container (`make test`) | 141s, and 185s for the final image (151 tests) |
| One full-scale walk-forward backtest | 45–103s depending on scenario and machine load (`wall_s_mean` in the summary) |

**Extrapolation, not a measurement.** On a ≥5MB/s connection the 110MB download takes about 22s instead of ~185s. Adding wheel install (~15s), a cached or fast base-image lookup (a few seconds) and the measured export (~30s) gives a cold build of about 70s, and `make run` about 2–2.5 min with the measured 45–76s demo. That is inside the 3-minute budget, though not by a wide margin on slower hardware. This machine's slow link pushes a cold build past it; with the dependency layer cached, `make run` took 51–84s here.
