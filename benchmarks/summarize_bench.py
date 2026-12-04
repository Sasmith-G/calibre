"""Median and min-max across repeated bench_engine runs (laptop CPUs throttle; one run is not a measurement).

    python benchmarks/summarize_bench.py  -> benchmarks/results/bench_engine_summary.json
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

RES = Path(__file__).parent / "results"


def walk(d, path=()):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from walk(v, path + (k,))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield path + (k,), float(v)


def main() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(RES.glob("bench_engine_run*.json"))]
    if not runs:
        raise SystemExit("no bench_engine_run*.json files")
    keys = None
    vals: dict[tuple, list[float]] = {}
    for r in runs:
        body = {k: v for k, v in r.items() if k != "environment"}
        flat = dict(walk(body))
        keys = flat.keys() if keys is None else keys
        for k, v in flat.items():
            vals.setdefault(k, []).append(v)
    out: dict = {"environment": runs[0]["environment"], "n_runs": len(runs), "metrics": {}}
    for k, vs in vals.items():
        out["metrics"][".".join(k)] = {"median": statistics.median(vs), "min": min(vs), "max": max(vs)}
    (RES / "bench_engine_summary.json").write_text(json.dumps(out, indent=1))
    show = [
        "pricing_kernels.100000.zspread_solves_per_s", "pricing_kernels.100000.ytm_solves_per_s",
        "pricing_kernels.10000.zspread_solves_per_s", "pricing_kernels.vectorisation_speedup_1000",
        "pricing_kernels.100000.max_abs_roundtrip_error_bp", "nss_curve.warm_start_fit.p50_ms",
        "nss_curve.cold_multistart_fit_ms", "service_in_process.engine_build_s",
        "service_in_process.single_valuation.p50_ms", "service_in_process.single_valuation.p99_ms",
        "service_in_process.full_universe_batch.valuations_per_s", "service_in_process.universe_summary.p50_ms",
        "service_in_process.trade_ingest.p50_ms", "service_in_process.retrain_blocking_s",
        "http.sequential_get_valuation.p50_ms", "http.sequential_get_valuation.p99_ms",
        "http.concurrent_4_clients.throughput_rps", "http.concurrent_16_clients.throughput_rps",
        "http.concurrent_16_clients.p50_ms", "http.concurrent_16_clients.p99_ms",
    ]
    for k in show:
        m = out["metrics"][k]
        print(f"{k:62s} median {m['median']:>12.4g}   range [{m['min']:.4g}, {m['max']:.4g}]")


if __name__ == "__main__":
    main()
