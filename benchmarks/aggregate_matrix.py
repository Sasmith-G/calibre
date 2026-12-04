"""Aggregate per-run backtest reports (reports/runs/*.json) into a committed summary.

    python benchmarks/aggregate_matrix.py [reports/runs]  -> benchmarks/results/matrix_summary.json
                                                           + prints a Markdown table
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)


def _cov(rep, method, which="genuine_prints"):
    return [lv["coverage"] for lv in rep["intervals"][method][which]["levels"]]


def _w90(rep, method):
    return next(x for x in rep["intervals"][method]["genuine_prints"]["levels"] if x["level"] == 0.9)["median_width_bp"]


def _cond(rep, key, bucket):
    blk = rep["conditional_coverage_calibre"][key][bucket]
    return blk["n"], next(x for x in blk["levels"] if x["level"] == 0.9)["coverage"]


def main() -> None:
    src = Path(sys.argv[1] if len(sys.argv) > 1 else "reports/runs")
    runs = [json.loads(p.read_text()) for p in sorted(src.glob("*_seed*.json"))]
    if not runs:
        raise SystemExit(f"no reports in {src}")
    by = defaultdict(list)
    for r in runs:
        by[r["scenario"]].append(r)
    out = {"environment": runs[0].get("environment"), "n_runs": len(runs), "levels": LEVELS, "scenarios": {}}
    for sc, rs in by.items():
        m = lambda f, rs=rs: statistics.fmean(f(r) for r in rs)  # noqa: E731
        s = lambda f, rs=rs: statistics.pstdev([f(r) for r in rs]) if len(rs) > 1 else 0.0  # noqa: E731
        row = {
            "seeds": sorted(r["seed"] for r in rs),
            "prints_scored_mean": m(lambda r: r["data"]["n_scored"]),
            "mae_vs_fair_bp": {k: m(lambda r, k=k: r["point_accuracy_prints"][k]["vs_fair_value"]["mae"])
                               for k in ("calibre", "carry_forward", "matrix")},
            "universe_illiquid_mae_bp": {k: m(lambda r, k=k: r["universe_daily_mae_vs_fair_bp"]["illiquid"][k])
                                         for k in ("calibre", "carry_forward", "matrix")},
            "coverage": {meth: [statistics.fmean(_cov(r, meth)[j] for r in rs) for j in range(len(LEVELS))]
                         for meth in rs[0]["intervals"]},
            "coverage90_sd_across_seeds": s(lambda r: _cov(r, "calibre")[2]),
            "median_width90_bp": {meth: m(lambda r, meth=meth: _w90(r, meth)) for meth in rs[0]["intervals"]},
            "interval_score90": {meth: m(lambda r, meth=meth: r["intervals"][meth]["genuine_prints"]["interval_score"][2])
                                 for meth in rs[0]["intervals"]},
            "unbounded_any_level": m(lambda r: max(x["unbounded"] for x in r["intervals"]["calibre"]["genuine_prints"]["levels"])),
            "coverage90_by_liquidity": {b: m(lambda r, b=b: _cond(r, "liquidity", b)[1]) for b in ("liquid", "semi", "illiquid")},
            "illiquid_n_mean": m(lambda r: _cond(r, "liquidity", "illiquid")[0]),
            "coverage90_by_rating": {b: m(lambda r, b=b: _cond(r, "rating_band", b)[1]) for b in ("AAA/AA+", "AA/AA-", "A", "BBB")},
            "filter": {k: m(lambda r, k=k: r["print_filter"][k]) for k in ("recall", "precision", "genuine_rejected_rate")},
            "pvalue_ks": m(lambda r: r["pvalue_uniformity_calibre"]["ks"]),
            "invariants_passed": all(r["passed"] for r in rs),
            "wall_s_mean": m(lambda r: r["timings_s"]["wall_incl_simulation"]),
        }
        if rs[0].get("regime_coverage_90"):
            row["regime_coverage90"] = {
                p: {meth: m(lambda r, p=p, meth=meth: r["regime_coverage_90"][p][meth])
                    for meth in ("calibre", "mondrian_norm", "split_norm", "gaussian")}
                for p in ("pre_event", "event_window", "post_event")
            }
        out["scenarios"][sc] = row
    dst = Path(__file__).parent / "results" / "matrix_summary.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"wrote {dst} ({len(runs)} runs)\n")
    print("| scenario | MAE vs fair bp (CALIBRE / carry / matrix) | coverage 50/80/90/95/99 | sd(cov90) | width90 bp | illiquid cov90 | invariants |")
    print("|---|---|---|---|---|---|---|")
    for sc, r in out["scenarios"].items():
        mae = r["mae_vs_fair_bp"]
        cov = " / ".join(f"{c:.3f}" for c in r["coverage"]["calibre"])
        print(f"| {sc} | {mae['calibre']:.2f} / {mae['carry_forward']:.2f} / {mae['matrix']:.2f} | {cov} | "
              f"{r['coverage90_sd_across_seeds']:.4f} | {r['median_width90_bp']['calibre']:.1f} | "
              f"{r['coverage90_by_liquidity']['illiquid']:.3f} | {'pass' if r['invariants_passed'] else 'FAIL'} |")


if __name__ == "__main__":
    main()
