# CALIBRE: REST API (v1)

Base URL: `http://localhost:8000/api/v1`. The live OpenAPI schema is served at `/docs` (Swagger UI) and `/openapi.json`.

Conventions:
- Spreads are continuously compounded Z-spreads in **bp** over the fitted NSS G-sec zero curve.
- Prices are per 100 of original face.
- `ytm_pct` is compounded at the coupon frequency (annual for zero-coupon bonds).
- Interval bounds are `[lo, hi]`. `null` means unbounded, and the interval carries `"unbounded": true`.
- Every valuation carries `state_seq` and `model_version`: the exact immutable engine state that produced it.
- Errors return `{"error": "..."}` (domain errors) or FastAPI's `{"detail": [...]}` (schema errors).

| Status | Meaning |
|---|---|
| 200 | OK |
| 404 | Unknown `bond_id` / `issuer_id` |
| 413 | Batch above 2000 items (engine-level guard) |
| 422 | Schema violation (extra fields are forbidden), invalid term sheet, matured bond |
| 503 | Engine still warming up (`Retry-After: 5`) |

## Health and model

### `GET /health`
```json
{"status": "ok", "version": "1.0.0", "uptime_s": 41.2, "build_seconds": 39.7}
```
`status` is one of `warming`, `ok` or `failed`. This endpoint never returns 503.

### `GET /model`
Returns the snapshot version, training and calibration windows, calibration score counts per calibration cell (rating band × liquidity, e.g. `"BBB / illiquid"`), ACI working α per cell and level, retrain status, number of live prints ingested, and universe size.

### `GET /monitoring`
Truth-free calibration monitoring:
- `backtest_prequential`: coverage and median width per method and level; coverage by liquidity bucket; rolling 20-day coverage series; ACI α paths; p-value histogram.
- `live`: coverage of prints ingested through `POST /trades` in this session.

### `GET /curve`
NSS parameters, fit RMSE (bp), a zero-curve grid and benchmark yields for the current curve date.

## Valuation

### `GET /bonds`
Every live bond with its point spread, 90% interval, liquidity bucket and days since last clean print. All rows come from one consistent state.

### `GET /bonds/{bond_id}/valuation?cashflows=true`
```json
{
 "bond_id": "SIM0001B01",
 "issuer_id": "ISS0001",
 "issuer_name": "MFG Issuer 001",
 "sector": "MFG",
 "seniority": "UNSECURED",
 "coupon": 0.1025,
 "freq": 4,
 "day_count": "ACT/ACT-ISDA",
 "maturity_date": "2026-10-02",
 "issue_size_cr": 29.7,
 "amortizing": false,
 "rating": "A-",
 "as_of": "2025-12-19",
 "settlement": "2025-12-22",
 "curve_date": "2025-12-18",
 "state_seq": 0,
 "model_version": "2025-12-05.27b970cf",
 "point": {
  "spread_bp": 423.7546,
  "clean_price": 99.9788,
  "dirty_price": 102.2534,
  "accrued": 2.2747,
  "ytm_pct": 10.2486,
  "modified_duration": 0.7245,
  "convexity": 0.7208,
  "dv01": 0.0074,
  "cs01": 0.0076,
  "spread_duration": 0.7387
 },
 "intervals": [
  {
   "level": 0.9,
   "spread_bp": [
    369.016,
    478.4933
   ],
   "clean_price": [
    99.5662,
    100.3931
   ],
   "ytm_pct": [
    9.6908,
    10.807
   ],
   "unbounded": false
  },
  {
   "level": 0.99,
   "spread_bp": [
    314.1425,
    533.3668
   ],
   "clean_price": [
    99.1543,
    100.8102
   ],
   "ytm_pct": [
    9.1325,
    11.3677
   ],
   "unbounded": false
  }
 ],
 "uncertainty": {
  "sigma_bp": 25.2445,
  "method": "calibre",
  "calibration_group": "illiquid",
  "group_scores": 113,
  "pooled_scores": 4000,
  "working_alpha": {
   "0.5": 0.455,
   "0.8": 0.1803,
   "0.9": 0.0886,
   "0.95": 0.0386,
   "0.99": 0.0079
  }
 },
 "decomposition": {
  "matrix_bp": 432.1437,
  "model_adjustment_bp": -8.389,
  "carry_forward_bp": 409.9393
 },
 "diagnostics": {
  "liquidity_bucket": "illiquid",
  "days_since_last_print": 151.0,
  "last_print_residual_bp": -22.2043,
  "issuer_peer_effect_bp": -0.3821,
  "issuer_peer_weight": 10.8174,
  "decayed_print_count": 0.0053,
  "notch_change_since_last_print": 0.0,
  "out_of_domain": []
 },
 "cashflows": [
  {
   "date": "2026-01-02",
   "amount": 2.5836,
   "time_years": 0.0301
  },
  {
   "date": "2026-04-02",
   "amount": 2.5274,
   "time_years": 0.2767
  }
 ]
}
```
Verbatim response from `calibre serve` (seed 7, `sector_shock`), with floats rounded to 4 dp and truncated to the 90%/99% levels and the first two cash flows for brevity; the full response lists all five levels and every remaining cash flow.

### `POST /valuations`
```json
{"bond_ids": ["SIM0001B01", "SIM0003B00"], "cashflows": false}
```
Returns `{"n": 2, "valuations": [...]}`. All items share one `state_seq`. Accepts 1–2000 ids.

### `POST /valuations/term-sheet`
Values a new issue or hypothetical bond with no trading history.
```json
{"issue_date": "2025-12-19", "maturity_date": "2030-12-19", "coupon": 0.085, "freq": 1,
 "day_count": "ACT/ACT-ISDA", "seniority": "SECURED", "issue_size_cr": 300,
 "sector": "NBFC", "rating": "A",
 "amortization": [{"date": "2029-12-19", "percent": 50}, {"date": "2030-12-19", "percent": 50}]}
```
Supply either `issuer_id` (it borrows that issuer's peer information and current rating, which `rating` may override) or both `sector` and `rating`.

Validation:
- maturity after issue, and tenor of 60 years or less
- `freq` ∈ {0, 1, 2, 4, 12}
- zero-coupon bonds must have coupon 0
- amortisation dates must be coupon dates and sum to 100

## Writes

### `POST /trades`
```json
{"trades": [{"bond_id": "SIM0001B01", "clean_price": 99.91, "size_cr": 10}]}
```
Each print is handled in four steps:
1. The observed spread is computed against the current curve.
2. The print is **scored against the interval issued before it** (`covered`).
3. It is screened by the fat-finger filter (`accepted`).
4. If accepted, it updates the bond's carry, the issuer peer statistics, the calibration buffer and the ACI tracker of its calibration cell.

Returns `observed_spread_bp`, `predicted_spread_bp`, `interval_90_bp`, `covered` per level, `accepted`, `liquidity_bucket` and the new `state_seq`.

### `POST /market/close`
End of day: refits the matrix on the trailing window (including today's prints) and advances `as_of` by one business day.

### `POST /model/retrain?block=false`
Single-flight retrain on history plus live prints, with an atomic swap when done. Returns `{"started": false, "state": "running"}` if a retrain is already in flight. Prints ingested during the fit are re-scored into the new calibration buffer.

## CSV input schema (bring your own data)

`calibre evaluate --data DIR` and `CALIBRE_DATA=DIR calibre serve` read:

| File | Columns |
|---|---|
| `issuers.csv` | `issuer_id, name, sector, rating` |
| `rating_actions.csv` (optional) | `date, issuer_id, rating` |
| `bonds.csv` | `bond_id, issuer_id, issue_date, maturity_date, coupon, freq, day_count, seniority, issue_size_cr, amortization` |
| `gsec_bonds.csv` | `bond_id, issue_date, maturity_date, coupon, freq, day_count` (6 or more benchmarks) |
| `gsec_quotes.csv` | `date, bond_id, clean_price` (quote dates define the business-day axis) |
| `trades.csv` | `trade_id, date, bond_id, clean_price, size_cr` |
| `meta.json` (optional) | `{"holidays": [...], "settlement_lag": 1}` |

Allowed values:
- `sector`: PSU, BANK, NBFC, HFC, INFRA, MFG, POWER
- `rating`: AAA … BBB-
- `seniority`: SECURED, UNSECURED, SUBORDINATED
- `day_count`: ACT/365F, ACT/360, ACT/ACT-ISDA, ACT/ACT-ICMA, 30/360, 30E/360

`amortization` is written as `YYYY-MM-DD:pct|YYYY-MM-DD:pct`, or left empty for a bullet bond.
