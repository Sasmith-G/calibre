# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration: **CALIBRE**

**Candidate Name:** Sasmith Goduguluri
**Institution & Roll Identifier:** Vellore Institute of Technology, Chennai | 23BPS1074
**GitHub Repository Link:** https://github.com/Sasmith-G/calibre
**Target Commit Hash:** `99b91d7f563e1ec347331f22aeec104c88e26f05` (content-complete commit; the only later commit records this hash)

## 1. Problem Definition
Most Indian corporate bonds rarely trade, yet they must be marked daily. Fair value must be inferred from sparse, noisy, sometimes erroneous prints of *other* bonds, and the uncertainty must be **honest**: a 90% interval should contain the next genuine print about 90% of the time, including for illiquid bonds and through regime breaks.

## 2. Solution Approach with Use Case
1. A desk loads term sheets, ratings, G-sec quotes and the trade tape (CSV or API).
2. CALIBRE fits the sovereign NSS curve daily and converts every print to a Z-spread.
3. For any bond, including an untraded new issue, it returns fair spread, price and yield with nested 50–99% intervals, risk measures, an estimate decomposition and applicability warnings.
4. New prints are scored against the interval issued *before* them, screened for fat fingers, then update state and calibration.

Trade-offs:
- **Spread target, not price:** comparable across bonds, and maps back to price exactly.
- **Conformal, not Bayesian:** no likelihood needed, and the noise is heavy-tailed.
- **Linear matrix plus GBM residual:** trees cannot extrapolate through +200bp shocks.

## 3. User Interface
A dependency-free web app with five views:
- **Valuation Desk:** interval ladder in spread, price or yield; evidence; cash flows; print entry.
- **Term-Sheet Pricer.**
- **Calibration Lab:** reliability diagram, rolling coverage, ACI trackers, p-values.
- **Sovereign Curve** and **Trade Blotter.**

## 4. System Architecture & Technical Approach
- **Pricing:** vectorised ISDA/ICMA day counts; schedules with end-of-month, stubs, amortisation and SEBI holiday rolls; safeguarded Newton (convex monotone price ⇒ global convergence), bisection making it total.
- **Matrix:** daily Huber-IRLS cross-section with ridge-to-yesterday, a fused notch penalty and sector×notch slopes.
- **Model:** ŷ = matrix + GBM residual (stale carry, empirical-Bayes issuer effect, staleness, rating drift). σ̂(x) comes from week-blocked cross-fitted residuals.
- **Uncertainty:** scores |y−ŷ|/σ̂; split-conformal quantile ⌈(n+1)(1−α)⌉ under **hierarchical Mondrian** calibration (rating × liquidity cell, then band, then pooled, per level); per-cell ACI with level-scaled steps.
- **Price intervals** follow through the monotone map, so coverage is identical.
- **One streaming path** feeds both the backtest and the service, which publishes immutable states and uses copy-on-write writers.

## 5. Invariants, Concurrency & Edge Conditions
151 tests (Hypothesis, invariant, adversarial, HTTP) prove:
- finite-sample coverage across three noise laws, including infinite variance;
- the deterministic ACI bound under an adversary that places every outcome just outside the interval;
- **no look-ahead**: perturbing the future leaves past outputs bitwise identical;
- bitwise determinism and batch invariance;
- nested intervals containing the point, and spread↔price inclusion parity;
- **snapshot consistency** under concurrent reads, writes and retrain swaps (each response re-derived from the state it cites); no lost updates; single-flight retrain.

Edge cases: matured bonds, unattainable prices, stubs, zero-coupon, amortising, holiday maturities, unknown issuers, tiny calibration groups, malformed input.

## 6. Empirical Benchmarks & Performance Metrics
Final hold-out: seeds 201–203 (tuning used seeds 1–3). Linux container, Ryzen 7 5700U. Coverage is scored on genuine prints chosen by ground truth.

| Scenario | MAE vs fair bp (CALIBRE / carry / matrix) | Coverage 50/80/90/95/99% | Illiquid cov@90 |
|---|---|---|---|
| base | 5.51 / 7.55 / 15.63 | .499/.799/.899/.950/.990 | .898 |
| sector shock | 6.37 / 8.22 / 16.61 | .499/.798/.899/.949/.990 | .900 |
| fat tails | 5.04 / 6.06 / 15.63 | .498/.798/.898/.947/.988 | .907 |
| sparse | 8.28 / 9.94 / 16.99 | .499/.799/.900/.949/.991 | .892 |
| combined stress | 7.83 / 9.56 / 17.42 | .499/.800/.900/.950/.990 | .908 |

- **All 24 runs pass every invariant**; remaining scenarios in BENCHMARKS.md.
- **Sector-shock event window at 90%:** CALIBRE 0.902, without ACI 0.889, Gaussian 0.947. The Gaussian baseline covers 0.574 at 50% and 0.977 at 99%.
- **Never-traded bonds (base):** 24.0bp error vs 38.4bp for matrix pricing.
- **Known gap:** BBB (<2% of prints) covers 0.74–0.87 at 90%, traced to recent rating migrations.
- **Serving, paired before/after:** 29.9 → 2.9ms per valuation; 20 → 96 HTTP rps at 16 clients.
- **Container demo:** 45–76s measured (laptop under varying load).

## 7. Trade-Off Analysis & Scalability Limits
- **Bitwise batch invariance** costs about 30% of kernel throughput (measured); accepted.
- **Immutable states** cost an O(bonds) copy per write but give lock-free, consistent reads.
- **HistGradientBoosting:** determinism and native NaN handling over raw speed.

**At 10×** (5k bonds, 300k prints):
- The startup walk-forward retrains dominate. Remedy: persist snapshots and replay only the tail.
- The single writer lock serialises ingestion. Remedy: shard by issuer.
- GIL-bound JSON assembly caps throughput near 100 rps. Remedy: columnar responses and multiple workers over a shared read-only snapshot store.

## 8. AI Assistance Audit Log
Built with Claude Code (Claude Opus 5.5). Eleven AI-introduced defects were caught by tests, backtests or benchmarks; see `docs/AI_AUDIT.md`. Two examples:
- The first print filter **rejected the genuine market** during the sector shock (precision 0.23) and locked re-priced bonds out permanently. Fix: print confirmation, hierarchical same-day moves and staleness-scaled thresholds.
- Calibration grouped only by liquidity **hid BBB overconfidence** (0.74–0.83) behind perfect marginal coverage. Fix: hierarchical Mondrian, validated on tuning seeds before the fresh hold-out.
