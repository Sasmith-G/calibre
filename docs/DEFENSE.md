# CALIBRE: Technical Defense Guide

This guide is the reasoning behind every significant decision, the alternatives I rejected, and the hard questions to expect, with straight answers. Section numbers in code docstrings point back here.

## 1. Framing decisions

**Why model the Z-spread rather than the price?**
Price depends on the rate curve, the coupon, the remaining cash-flow geometry and the accrual, all of which are known and deterministic. Spread isolates the unknown part, credit plus liquidity, and is far more comparable across bonds and days. The deterministic pricing core converts back to price exactly. Because price is strictly decreasing in spread, the interval converts with **identical coverage**: {s ∈ [a,b]} ⇔ {P(s) ∈ [P(b),P(a)]}. A Hypothesis property test checks this inclusion parity, and the backtest re-checks it on 400 real predictions.

**Why a matrix plus a residual GBM instead of one big model?**
Trees cannot extrapolate. In an IL&FS-style blow-out, NBFC spreads move 200bp+ beyond anything in the training window, and a tree regressor would cap them. The linear matrix (re-fitted daily) carries the market *level*; the GBM learns the bounded *deviation*: stale carry, issuer effects, rating drift and liquidity. In the sector-shock scenario the model still beats carry-forward on MAE against fair value (see BENCHMARKS.md).

**Why ridge-to-yesterday and a fused notch penalty in the matrix?**
On a given day most rating×sector cells have no prints. Plain ridge would shrink them to zero; ridge toward yesterday's coefficients is a random-walk prior, a Kalman filter with a fixed gain. The fused penalty (θ_k − θ_{k+1})² lets BBB+ borrow strength from BBB and A-. The sector×notch slopes exist because credit beta rises with spread level, the empirical basis of DTS (duration-times-spread) risk models. Without them, a sector shock looks like an outlier for every low-rated name.

**Why conformal prediction and not Bayesian or quantile regression?**
The brief asks for *mathematically sound* confidence. Bayesian credible intervals are only as good as the likelihood, and our noise is Student-t with occasional contamination. Quantile regression has no finite-sample guarantee. Split conformal gives P(y ∈ C(x)) ≥ 1−α under exchangeability with **no distributional assumption**. The Gaussian baseline shows why this matters: at 50% it covers ~60% and at 99% only ~97.5%, because heavy tails break it in both directions.

**Why normalised scores, Mondrian groups and ACI on top?**
- **Normalised scores** |y−ŷ|/σ̂(x) make widths adaptive: a liquid AAA gets a tight interval and a 150-day-stale BBB gets a wide one, with the guarantee intact. The interval score improves over constant-width split conformal.
- **Hierarchical Mondrian** (rating band × liquidity cells, falling back cell → band → pooled) gives the guarantee *within* a group such as "BBB, illiquid", the population the brief is about. A first version grouped by liquidity only. Its backtests showed BBB 90% coverage of 0.74–0.83: BBB scores were pooled with investment-grade ones, so the pooled quantile was too narrow for them. See BENCHMARKS.md §3 for how the fix was validated on tuning seeds before the final hold-out run.
- **ACI** handles non-exchangeability. Markets drift, and ACI's bound is deterministic: it holds for *any* sequence, adversarial included. The tests drive it with an adversary that places every outcome just outside the interval, and the bound still holds.

## 2. Hard questions

**"Your data is simulated. Isn't this circular?"**
Three defences:
1. **The simulator is richer than the model.** It has latent issuer random walks, rating-dependent factor betas, Student-t noise, retail and size heteroscedasticity, rating migration, fat-finger prints and regime events. The engine sees only prices, term sheets and public ratings, and its functional form is not the data-generating process (DGP).
2. **Hyper-parameters were tuned on seeds 1–3 only.** Every reported number uses seeds 101+ and scenarios with structurally different stress.
3. **The guarantees do not depend on the simulator.** Prequential coverage needs no ground truth. `calibre evaluate --data DIR` runs it on any CSV dataset, and the service monitors it live.

Ground truth is needed only for *point accuracy against fair value*, which no real dataset can provide for untraded bonds.

**"Coverage is marginal. What about one specific bond?"**
That is correct, and no method can give per-bond (conditional) coverage without assumptions. We get closer through normalisation (difficulty-adaptive width) and hierarchical Mondrian cells (a guarantee conditional on rating band × liquidity). We also surface **applicability warnings** (unseen issuer, out-of-range tenor) so a user knows when a point sits outside the training envelope. Coverage by rating band and liquidity bucket is reported in every backtest.

**"Why do some 99% intervals come back unbounded?"**
That is ACI doing its job. When a group has recently missed more than its budget at 99%, the working α crosses zero and the only interval consistent with the guarantee is the whole line. Clipping α would silently void the bound. I made the case rare in two principled ways:
1. **Per-level hierarchical fallback.** A group with n scores cannot certify α < 1/(n+1), so at that level it walks cell → rating band → pooled instead of returning ∞.
2. **Level-scaled step γ_j ∝ √(α_j(1−α_j)).** At 99% a miss moves α by (1−α)γ but a hit by only αγ. An unscaled tracker hits zero after a handful of clustered misses.

On tuning seeds this cut unbounded rows about 4× with no change at 90% (`benchmarks/results/tune_aci.json`). Remaining occurrences are explicitly flagged in the API and UI.

**"How did you choose γ = 0.002?"**
I swept γ ∈ {0, 0.0005, 0.001, 0.002, 0.005, 0.01} on tuning seeds 1–3 in the two stress scenarios. Larger γ improves event-window coverage (worst deviation: 5.9pp at γ=0, 2.1pp at 0.002, 0.97pp at 0.005) but produces more unbounded rows. γ=0.002 is the knee of that curve. The full table is committed.

**"Where could information leak?"**
1. **Features as-of t−1.** This is enforced by structure: the day's prints enter the state only after prediction. It is tested by perturbing all future prints and asserting bitwise-identical past features, predictions and intervals.
2. **Scale-model training.** Cross-fitted on whole alternating weeks: same-bond, same-day prints would leak under random folds.
3. **Train/calibration split.** By time; calibration is always the most recent part of the window.
4. **Filter.** Uses only engine-visible information; ground truth never enters `inference/`.

**"The print filter could throw away the real market move."**
That was the first version's actual bug, and the fix is the most instructive part of the project. During the sector shock, precision collapsed to 0.23: it rejected genuine shock prints. Some bonds also entered a *death spiral*, where every print was rejected because rejected prints never update state. Fixes:
- hierarchical same-day move estimation (sector×band, then sector)
- staleness-scaled thresholds (√(1+age/τ), since random-walk variance is linear in time)
- **print confirmation**: two independent prints that agree are accepted

Precision under shock rose to about 0.6–0.7, and genuine rejections fell from 1% to under 0.2%. Each failure mode has an adversarial test.

**"What happens at 10× scale?"**
See SUBMISSION.md §7. In short:
- Valuation is O(features) per bond with no per-request training.
- The bottlenecks are (a) the walk-forward rebuild at startup (11 snapshot fits, 25–41s measured in total), (b) Python-level per-request serialisation, and (c) the single writer lock.
- Remedies:
  - persist snapshots instead of rebuilding
  - shard the universe by issuer for writers, since state is per bond/issuer and the matrix is global but daily
  - move the hot path to batched endpoints (full-universe valuation is already one vectorised call)
  - run uvicorn workers behind a shared read-only snapshot store

**"Why HistGradientBoosting and not LightGBM or XGBoost?"**
- Equivalent histogram algorithm, with native NaN and categorical handling.
- Deterministic with a fixed seed.
- One fewer native dependency to pin and hash.

At 10–20k rows a single fit takes about 1s (measured in isolation). It is not the serving bottleneck.

**"Why no React?"**
The UI is about 870 lines of dependency-free HTML, CSS and ES modules with hand-rolled SVG charts. There is no npm, no lockfile and no CDN, so nothing can fail during container build and there is zero front-end supply-chain surface. The 3-minute build budget is spent where it matters.

**"Is the solver robust?"**
Price is convex and strictly decreasing in yield and spread for non-negative cash flows, so Newton converges monotonically once it is left of the root, and every iterate is clipped to a bracket. Rows that do not converge finish by vectorised bisection. Unattainable prices (prices above the undiscounted maximum, or ≤ 0) return NaN with `converged=False`. 300+ Hypothesis cases per property cover random bonds, frequencies, day counts and settlement dates.

## 3. Conventions implemented (Indian corporate debt)

- ACT/ACT ISDA accrual. SEBI's 2015 circular mandates actual/actual for corporate bonds.
- Coupons paid on a holiday move to the next business day, with accrual to the original date.
- Redemption on a holiday moves to the **preceding** business day.
- T+1 settlement.
- Staggered redemption: coupons accrue on outstanding notional.
- G-sec benchmarks use 30/360 semi-annual coupons, consistent with Indian G-sec practice, and an NSS curve (the CCIL/FIMMDA valuation-curve family).

## 4. Known limitations (stated, not hidden)

- **Embedded options** (call/put) are not priced; no YTW or OAS is computed. The term-sheet model is bullet or amortising only.
- **Record-date / ex-interest periods** are not modelled.
- **Holiday calendar:** only fixed-date national holidays are pre-loaded; moving festival holidays come via `meta.json`.
- **Exchangeability** across issuers in the same bucket is assumed for the finite-sample guarantee. Correlated shocks violate it, which is why ACI exists. ACI's guarantee is long-run, not per-day.
- **BBB conditional coverage** at 90% is 0.74–0.87 on the hold-out (all other bands 0.896–0.908). Diagnosis: stable BBB bonds cover 0.91–0.95, while bonds with a *recent rating migration* cover about 0.73. Migration events are rare (70–105 prints per run), so neither σ̂ nor the per-cell ACI tracker sees enough of them to learn. Proposed remedies: a migration-aware calibration dimension with an informative prior, or σ̂ trained with up-weighted transition events. I chose not to keep slicing calibration cells, because that cannot fix data scarcity.
- **Fair-value accuracy** for never-traded bonds in a shocked sector is the weakest number, as it must be: there is no information about them beyond rating, sector and tenor.
- **Size of the live calibration buffer.** It is capped at 4000 scores per group (cell, band and pooled each), which bounds adaptation speed and memory; this is a tunable trade-off.
