# CALIBRE: Architecture

CALIBRE values corporate bonds that rarely trade. For each bond it returns a point estimate (Z-spread, clean and dirty price, yield) and prediction intervals at five nominal levels (50/80/90/95/99%). The interval coverage is guaranteed in finite samples (marginally) and on average over the long run (online).

## 1. Layered design

```mermaid
flowchart TB
  subgraph IN["Inputs (CSV or simulator) - calibre.market"]
    TS[Term sheets & issuers]
    RA[Rating actions]
    GQ[G-sec benchmark quotes]
    TP[Trade prints]
  end
  subgraph PR["Pricing core (deterministic, vectorised) - calibre.pricing"]
    DC[Day counts ISDA/ICMA/30-360] --> SCH[Schedules: EOM, stubs, amortisation,<br/>SEBI following/preceding rolls]
    SCH --> CF[Padded cash-flow batches]
    CF --> K[Newton+bisection kernels<br/>price&lt;-&gt;yield, price&lt;-&gt;Z-spread]
    K --> NSS[Daily NSS curve fit]
  end
  subgraph INF["Inference (as-of, leakage-safe) - calibre.inference"]
    OBS[Observed Z-spreads] --> FIL[Print filter<br/>hierarchical move + confirmation]
    FIL --> MAT[Daily matrix: Huber IRLS,<br/>ridge-to-prior, fused notch penalty]
    MAT --> FEAT[Features: carry, issuer EB effect,<br/>age, rating drift, liquidity]
    FEAT --> GBM[GBM residual point model<br/>+ cross-fitted scale model]
    GBM --> CONF[Normalised hierarchical Mondrian conformal<br/>cell -> band -> pooled, + per-cell ACI]
  end
  subgraph SVC["Service - calibre.service"]
    ST[(Immutable EngineState<br/>seq, snapshot, calib, market)]
    API[FastAPI + static web UI]
  end
  subgraph EV["Evaluation - calibre.evaluation"]
    BT[Walk-forward backtest vs truth]
    PQ[Prequential monitor - truth-free]
  end
  IN --> PR --> INF --> SVC
  INF --> EV
  CONF -- "spread interval -> monotone map -> price/yield interval" --> K
```

Dependencies point one way: `pricing` ← `market` ← `inference` ← `evaluation`/`service`. Simulator ground truth (`MarketTruth`) is never passed into `inference` or `service`. A test checks that no truth column is ever written to an engine-facing CSV.

## 2. One code path for backtest and production

`inference.pipeline.StreamingPipeline` processes each business day *t* in strict order:

```mermaid
sequenceDiagram
  participant S as MarketState (close t-1)
  participant M as Deployed snapshot
  participant C as Calibration (buffer + ACI)
  participant F as Print filter
  Note over S: features for day-t prints use ONLY state as of t-1
  S->>M: X(t), matrix(t-1)
  M->>C: yhat, sigma(x)
  C-->>C: issue intervals (prequential)
  F->>F: screen day-t prints (engine-side, no truth)
  C-->>C: append accepted scores, ACI step per calibration cell
  F->>S: apply accepted prints, refit matrix -> close t
  Note over M: every 20 days: train on trailing window,<br/>split by time into train / calibration, swap
```

The service builds its state by running this same pipeline over the full history, then continues online. So the benchmark numbers come from the code that serves.

## 3. Mathematical formulation

**Target.** For trade *i* on bond *b*, the observed Z-spread *y* solves

  P_dirty = Σ_k CF_k · exp(−(z(t_k) + y) · t_k)

against that day's fitted NSS zero curve *z*. The spread is the inference target because it is roughly stationary across tenors and dates, while prices are not.

**Decomposition.** ŷ(x) = m_{t−1}(x) + g(x), where

* *m* is the daily linear **matrix**, the market level. It is linear so it extrapolates under regime shifts (+200bp sector shocks), which trees cannot do.
* *g* is a gradient-boosted model of the bounded residual: stale-print carry, issuer peer effect, rating drift, liquidity. It uses an L1 loss, so it estimates a conditional median that is robust to heavy tails.

**Uncertainty.** The score is s = |y − ŷ| / σ̂(x). σ̂ is fitted on cross-fitted residuals (folds of whole alternating weeks), so it never sees its own in-sample fit. Calibration is **hierarchical Mondrian** over 12 cells, rating band (AAA/AA+, AA/AA-, A, BBB) × liquidity bucket. The quantile q̂ is the ⌈(n+1)(1−α)⌉-th smallest score of the most specific group able to certify the level: cell, then rating band, then pooled. The interval is ŷ ± q̂·σ̂.

**Online correction (ACI, per calibration cell, level-scaled).** The working level updates as

  α_{t+1} = α_t + γ_j · Σ_{i∈batch}(α − err_i),  with γ_j = γ·√(α_j(1−α_j))/0.3 and γ = 0.002.

This gives |mean err − α| ≤ (max(α₁, 1−α₁) + γ_j·B)/(γ_j·T) for *any* outcome sequence.

**Price and yield intervals.** Dirty price is strictly decreasing in spread, so [s_lo, s_hi] maps to [P(s_hi), P(s_lo)] and the event {s ∈ I} equals the event {P(s) ∈ P(I)}. Coverage therefore transfers **exactly**. The same holds for yield through price.

## 4. Data structures and runtime primitives

| Concern | Choice | Why |
|---|---|---|
| Dates | `numpy.datetime64[D]` + `busday_offset` calendars | Vectorised day counts and rolls; no per-row Python `date` math in hot paths |
| Cash flows | Dense padded `(n, m)` arrays + mask (`CashflowBatch`) | One Newton iteration for 100k bonds is ~5 numpy ops; padding waste is small (m ≤ 60) |
| Solvers | Safeguarded Newton + vectorised bisection fallback | Price is convex and monotone in yield/spread, so Newton converges globally. Bisection makes the solver *total*: it returns a root or NaN, never hangs or raises |
| Curve | NSS with multi-start cold fit and warm start | The NSS objective is non-convex in τ. Warm start costs ~20ms per day (measured p50) |
| Matrix | Closed-form IRLS on a ~31-dim design | Deterministic, milliseconds per day, no optimiser state |
| ML | scikit-learn `HistGradientBoostingRegressor` | Native NaN handling (missing carry and peer data are informative), native categoricals, histogram binning is fast on 10⁴–10⁵ rows, deterministic |
| Calibration | Immutable FIFO `ScoreBuffer` with a parent map (cell → band → pooled), sorted copies cached | O(log n) quantiles and p-values; immutability gives free snapshot isolation |
| Per-bond memory | Lazily decayed `(value, last_ordinal)` arrays | O(1) update per print with exact exponential decay in business days |
| Service state | One frozen `EngineState` reference; copy-on-write writers | Lock-free reads and consistent snapshots; every response carries `state_seq` |

## 5. Concurrency model

* **Readers** (valuations, universe, model info) read `self._state` once. Assigning a reference is atomic, so a request can never see model N alongside calibration N+1.
* **Writers** (`ingest_trades`, `close_day`, retrain swap) take one lock, copy, mutate the copy and publish it, so `seq` increases strictly.
* **Retrain** is single-flight (a non-blocking lock). The heavy fit runs outside the writer lock on a frozen copy. On swap, prints ingested during the fit are re-scored with the new model and appended to its calibration buffer, so none are lost (tested with a gated mock).
* **Readiness vs liveness:** the process serves `/health` immediately and returns 503 + `Retry-After` until the walk-forward build finishes.

## 6. Failure semantics

| Input | Behaviour |
|---|---|
| Price outside the attainable range (fat finger) | Solver returns NaN with `converged=False`; the print is rejected; nothing crashes |
| Matured bond | `valid=False` in the batch; API returns 422 |
| Calibration group too small for a level | Pooled quantile for that level (valid, marginal) |
| ACI α ≤ 0 | Unbounded interval, flagged `unbounded: true` (theory-mandated, never silently clipped) |
| Unknown issuer, unseen category or out-of-range tenor | Valued, plus an `out_of_domain` warning list |
| Bad CSV | `DataValidationError` naming the file, column and offending values |
