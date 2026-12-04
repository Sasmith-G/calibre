# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration: **CALIBRE**

**Candidate Name:** _[Full Name]_
**Institution & Roll Identifier:** _[College Name | Roll Number]_
**GitHub Repository Link:** _[URL]_
**Target Commit Hash:** _[SHA]_

## 1. Problem Definition
Most Indian corporate bonds trade rarely or never, yet they must be marked daily. The engine has to infer a fair value from sparse, noisy, sometimes erroneous prints of *other* bonds. It must also state its uncertainty **honestly**: a "90% interval" must contain the next real print about 90% of the time, including for illiquid bonds and through market regime breaks.

## 2. Solution Approach with Use Case
1. **Input:** a desk loads term sheets, ratings, G-sec quotes and a trade tape (CSV or API).
2. **Pricing core:** fits the sovereign NSS curve daily and converts every print into a Z-spread.
3. **Valuation:** for any bond, including a never-traded new issue, CALIBRE returns a fair spread, price and yield with nested 50–99% intervals, risk measures, a decomposition of the estimate, and applicability warnings.
4. **Ingestion:** new prints are scored against the interval issued *before* them, screened for fat fingers, then update state and calibration online.

Trade-offs:
- **Spread target, not price.** It is comparable across bonds, and converts back to price exactly.
- **Conformal, not Bayesian.** It needs no likelihood, and the noise is heavy-tailed.
- **Linear matrix plus GBM residual.** Trees cannot extrapolate through +200bp shocks.

## 3. User Interface
A dependency-free web app with five views:
- **Valuation Desk:** universe; interval ladder in spread, price or yield; evidence; cash flows; print entry.
- **Term-Sheet Pricer.**
- **Calibration Lab:** reliability diagram, rolling coverage, ACI trackers, p-values.
- **Sovereign Curve.**
- **Trade Blotter.**

## 4. System Architecture & Technical Approach
- **Pricing:** vectorised ISDA/ICMA day counts; schedules with end-of-month, stubs, amortisation and SEBI holiday rolls; safeguarded Newton solvers (price is convex and monotone, so convergence is global), with bisection making them total.
- **Matrix:** a daily Huber-IRLS cross-section with ridge-to-yesterday (random-walk prior), a fused notch penalty and sector×notch slopes.
- **Model:** ŷ = matrix + GBM(residual features: stale-print carry, empirical-Bayes issuer effect, age, rating drift). σ̂(x) comes from a scale model fitted on week-blocked cross-fitted residuals.
- **Uncertainty:** normalised scores |y−ŷ|/σ̂; split-conformal quantile ⌈(n+1)(1−α)⌉ per liquidity bucket (Mondrian) with a per-level pooled fallback; per-bucket ACI with level-scaled steps.
- **Price intervals** follow the spread intervals through the monotone price map, so coverage is identical.
- **One streaming code path** builds both the backtest and the live state. The service publishes immutable states with copy-on-write writers.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed and tested (149 tests: Hypothesis properties, invariants, adversarial, HTTP):
- **Finite-sample coverage** 1−α ≤ P ≤ 1−α+1/(n+1), checked for three noise families incl. infinite variance.
- **Deterministic ACI long-run bound** under an adversary that places every outcome just outside the interval.
- **No look-ahead:** perturbing future prints leaves past outputs bitwise identical.
- **Bitwise determinism and batch invariance.**
- **Nested intervals** containing the point; **spread↔price inclusion parity**.
- **Snapshot consistency** under concurrent reads, writes and a retrain swap (responses re-derived from the state they cite); no lost updates; single-flight retrain that re-scores prints arriving mid-fit.

Edge cases tested: matured bonds, unattainable prices, stubs, zero-coupon, amortising and holiday maturities, unknown issuers, tiny calibration groups, malformed CSV/JSON.

## 6. Empirical Benchmarks & Performance Metrics
Out-of-sample seeds 101–103 (γ tuned on seeds 1–3 only), 8 scenarios, Linux container, Ryzen 7 5700U. Coverage is scored on genuine prints chosen by ground truth, not by the engine's filter.

{MATRIX_TABLE}

- **Sector shock, event window, 90%:** CALIBRE {EV_CAL} vs no-ACI {EV_NOACI}. The Gaussian baseline is miscalibrated at both ends ({G50} at 50%, {G99} at 99%).
- **Kernels:** {ZS}k Z-spread solves/s at 100k bonds, 30× faster than a scalar loop, round-trip error < 3e-6 bp.
- **Serving:** 1.9 ms p50 per valuation; 132 HTTP rps with 16 clients (after the fix, from 27).
- **Run time:** demo 45s in the container.

## 7. Trade-Off Analysis & Scalability Limits
- **Dense padded cash-flow arrays** trade memory for vectorisation.
- **HistGradientBoosting** gives determinism and native NaN handling, at the cost of peak speed.
- **Immutable states** cost a copy per write (O(bonds)) but give lock-free consistent reads.

**At 10×** (5k bonds, 300k prints):
- The startup walk-forward (≈11 GBM retrains) would take roughly 10 minutes. Remedy: persist snapshots and replay only the tail.
- The global writer lock serialises ingestion. Remedy: shard state by issuer; the matrix refit stays an end-of-day batch.
- Python per-row JSON assembly limits batch throughput. Remedy: columnar responses, plus multiple uvicorn workers over a shared read-only snapshot store.

## 8. AI Assistance Audit Log
Built with Claude Code (Claude Opus 5.5). Eleven AI-introduced defects were caught by tests, backtests or benchmarks; see `docs/AI_AUDIT.md`. Two examples:
- The first print filter **rejected the real market** during the sector shock (precision 0.23) and locked re-priced bonds out permanently, because rejected prints never update state. Fix: print confirmation, hierarchical same-day moves and staleness-scaled thresholds (precision ≈ 0.6–0.7).
- Valuations **depended on batch composition** in the last ULP, through BLAS gemv blocking and length-dependent pairwise sums. Fix: padding-invariant reductions, locked in by a bitwise test.
