# CALIBRE: Conformal Spread Inference Engine for Illiquid Fixed Income

> **Yubi Engineering Campus Challenge, Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

CALIBRE prices corporate bonds that rarely or never trade. For every bond it returns a fair **Z-spread, clean and dirty price and yield**, together with **prediction intervals at 50/80/90/95/99%**:

- **finite-sample valid:** split conformal, with no distributional assumption
- **difficulty-adaptive:** normalised scores, and hierarchical Mondrian calibration per rating band × liquidity cell
- **robust to regime shifts:** per-cell Adaptive Conformal Inference, with a deterministic long-run bound

Spread intervals map to price and yield intervals with **exactly** the same coverage, because price is strictly monotone in spread.

```
make run        # build the container and run the end-to-end demo  (~2–2.5 min with a cold build; ~1–1.5 min cached; see docs/BENCHMARKS.md §7)
```

<details><summary>No <code>make</code> (e.g. Windows)?</summary>

```
docker build -t calibre:1.0.0 . && docker run --rm calibre:1.0.0
```
</details>

## What `make run` does

It runs a single deterministic pipeline on the sample evaluation market (seed 101, `sector_shock` scenario: 490 bonds, 140 issuers, 250 business days, ~29k prints including an IL&FS-style +220bp NBFC blow-out with downgrades):

1. **Simulate** the market. Ground truth is kept separately and is never visible to the engine.
2. **Fit** a Nelson–Siegel–Svensson G-sec curve every day; solve every print's Z-spread.
3. **Walk forward** day by day. Predict each print *before* seeing it, screen fat-finger prints, update state, retrain every 20 days, and recalibrate online.
4. **Score** against ground truth: point accuracy against latent fair value, coverage by level, liquidity bucket, rating band and regime, and ablations against Gaussian and plain-conformal baselines.
5. **Check invariants:**
   - nested intervals
   - point inside every interval
   - finite outputs
   - spread↔price coverage parity
   - |coverage₉₀ − 0.90| ≤ 3pp

   The exit code is non-zero if any of these fails.

Reports go to `reports/runs/*.json` and `SUMMARY.md` inside the container. Use `make evaluate` for the full 8-scenario × 3-seed matrix with reports written to the host.

## Other commands

| Command | Purpose |
|---|---|
| `make serve` | API + web UI at **http://localhost:8000** (`/docs` for OpenAPI) |
| `make test` | Full test suite in a container: unit, property-based, invariant, adversarial, integration and concurrency (151 tests) |
| `make evaluate` | All scenarios × out-of-sample seeds 101–103 |
| `make bench` | Latency and throughput benchmarks (`benchmarks/results/bench_engine.json`) |
| `docker run --rm -v $PWD/mydata:/data calibre:1.0.0 evaluate --data /data` | **Bring your own data:** walk-forward prequential calibration on your CSVs (schema in [docs/API.md](docs/API.md)) |
| `docker run --rm calibre:1.0.0 evaluate --scenario fat_tails --seed 555` | Any scenario, any out-of-sample seed |

Local (no Docker, Python 3.11): `make local-install && make local-run`.

## Architecture in one picture

```
  CSV / simulator ─► pricing core ─────────────────────► inference ──────────────────────────► service
  term sheets        day counts (ISDA/ICMA/30-360)       print filter (confirmation)            immutable EngineState
  ratings            schedules (EOM, stubs, amort.,       daily matrix (Huber, ridge-to-prior,   copy-on-write writers
  G-sec quotes         SEBI following/preceding)            fused notch penalty)                 single-flight retrain
  prints             vectorised Newton+bisection          as-of features (carry, issuer EB)      FastAPI + web UI
                     NSS curve (multi-start/warm)         GBM residual + cross-fit scale
                                                          hierarchical Mondrian conformal + per-cell ACI
                                       evaluation: walk-forward vs truth · prequential (truth-free)
```

Details, diagrams and the maths are in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Repository layout

```
├── README.md            this file
├── SUBMISSION.md        technical write-up (≤800 words, prescribed template)
├── Dockerfile           digest-pinned base image, hash-locked deps; runtime + test targets
├── Makefile             run / serve / test / evaluate / bench / lock
├── requirements.lock    runtime closure, --require-hashes  (requirements.in = intent)
├── requirements-dev.lock
├── pyproject.toml
├── src/calibre/
│   ├── pricing/         daycount, calendar, bond schedule, cash-flow batches, kernels, NSS curve, analytics
│   ├── market/          reference data, MarketData schema + CSV I/O, ground-truth simulator
│   ├── inference/       universe/curves, matrix, as-of state + print filter, models, conformal, pipeline
│   ├── evaluation/      metrics, walk-forward backtest, prequential monitor, reports
│   ├── service/         concurrency-safe engine, FastAPI app, request schemas
│   ├── web/             dependency-free UI (ES modules + SVG charts)
│   └── cli.py           calibre demo | evaluate | simulate | serve | value
├── tests/               unit · invariants · adversarial · integration
├── benchmarks/          bench_engine.py, tune_aci.py, results/*.json
├── data/sample/         sample evaluation market (CSV)
└── docs/                ARCHITECTURE · API · DEFENSE · BENCHMARKS · AI_AUDIT
```

## The web UI

![Valuation Desk: an illiquid bond 128 days since its last print, with nested calibrated intervals, decomposition, risk and evidence](docs/img/desk.png)

![Calibration Lab: reliability diagram, rolling coverage through the sector shock, ACI trackers, p-value histogram, method comparison](docs/img/lab.png)

| View | What it shows |
|---|---|
| **Valuation Desk** | Searchable universe with 90% bands and staleness. Per-bond view: nested interval ladder (spread / price / yield), estimate decomposition, risk (duration, convexity, DV01, CS01), evidence, applicability warnings, cash flows, and "record a print" |
| **Term-Sheet Pricer** | Value a new issue or hypothetical bond (incl. amortisation) for an existing or first-time issuer |
| **Calibration Lab** | Reliability diagram, rolling coverage through the regime break, ACI α per rating band, coverage by liquidity, p-value histogram, method comparison, live session monitor |
| **Sovereign Curve** | Fitted NSS zero curve against benchmark yields |
| **Trade Blotter** | Ingest prints; see each one scored against the interval issued *before* it |

## Documentation

- [SUBMISSION.md](SUBMISSION.md): the write-up
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): design, data flow, maths, concurrency model
- [docs/API.md](docs/API.md): REST reference and CSV schema
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md): every measured number, with environment
- [docs/DEFENSE.md](docs/DEFENSE.md): decision rationale and hard questions
- [docs/AI_AUDIT.md](docs/AI_AUDIT.md): AI usage and the defects it introduced
