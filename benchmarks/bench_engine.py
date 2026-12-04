"""Latency / throughput benchmarks. Every number is measured on the machine that runs it.

    PYTHONPATH=src python benchmarks/bench_engine.py     -> benchmarks/results/bench_engine.json
"""

from __future__ import annotations

import json
import socket
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from calibre.evaluation.report import environment  # noqa: E402
from calibre.market.simulator import MarketConfig, simulate  # noqa: E402
from calibre.pricing.cashflows import batch_for_schedule, build_batch  # noqa: E402
from calibre.pricing.curve import NSSParams, fit_nss, nss_zero  # noqa: E402
from calibre.pricing.kernels import price_from_zspread, yield_from_price, zspread_from_price  # noqa: E402


def pct(xs, q):
    return float(np.percentile(np.asarray(xs) * 1e3, q))  # ms


def lat_summary(xs):
    return {"n": len(xs), "p50_ms": round(pct(xs, 50), 3), "p95_ms": round(pct(xs, 95), 3),
            "p99_ms": round(pct(xs, 99), 3), "mean_ms": round(statistics.fmean(xs) * 1e3, 3)}


def bench_kernels(sim) -> dict:
    uni_bonds = sim.data.corporate_bonds()
    scheds = [b.schedule for b in uni_bonds.values()]
    rng = np.random.default_rng(0)
    out = {}
    curve = NSSParams(0.0715, -0.012, -0.015, 0.01, 1.4, 10.0).as_array()
    for n in (1_000, 10_000, 100_000):
        pick = rng.integers(0, len(scheds), n)
        settle = np.datetime64("2025-06-02") + rng.integers(0, 120, n).astype("timedelta64[D]")
        t0 = time.perf_counter()
        cb = build_batch([scheds[i] for i in pick], settle)
        t_build = time.perf_counter() - t0
        zero = nss_zero(cb.times, curve)
        s_true = rng.uniform(0.002, 0.08, n)
        dirty = price_from_zspread(cb, zero, s_true)
        t0 = time.perf_counter()
        r = zspread_from_price(cb, zero, dirty)
        t_z = time.perf_counter() - t0
        t0 = time.perf_counter()
        y = yield_from_price(cb, dirty)
        t_y = time.perf_counter() - t0
        err = float(np.nanmax(np.abs(r.value - s_true))) * 1e4
        out[str(n)] = {
            "cashflow_batch_build_s": round(t_build, 4),
            "zspread_solve_s": round(t_z, 4), "zspread_solves_per_s": round(n / t_z),
            "ytm_solve_s": round(t_y, 4), "ytm_solves_per_s": round(n / t_y),
            "newton_iterations": r.iterations, "converged": float(r.converged.mean()),
            "max_abs_roundtrip_error_bp": err, "ytm_converged": float(y.converged.mean()),
        }
    # scalar loop baseline (one row per call) to quantify vectorisation
    n = 1_000
    pick = rng.integers(0, len(scheds), n)
    settle = np.datetime64("2025-06-02")
    batches = [batch_for_schedule(scheds[i], settle) for i in pick]
    zs = [nss_zero(b.times, curve) for b in batches]
    ps = [price_from_zspread(b, z, 0.03) for b, z in zip(batches, zs)]
    t0 = time.perf_counter()
    for b, z, p in zip(batches, zs, ps):
        zspread_from_price(b, z, p)
    t_scalar = time.perf_counter() - t0
    out["scalar_loop_1000_s"] = round(t_scalar, 4)
    out["vectorisation_speedup_1000"] = round(t_scalar / out["1000"]["zspread_solve_s"], 1)
    return out


def bench_curve(sim) -> dict:
    data = sim.data
    bench = data.benchmark_bonds()
    q = data.gsec_quotes
    times = []
    prev = None
    for d, grp in list(q.groupby("date"))[:60]:
        settle = data.settle(np.array([np.datetime64(d)] * len(grp)))
        cb = build_batch([bench[b].schedule for b in grp["bond_id"]], settle)
        dirty = grp["clean_price"].to_numpy() + cb.accrued
        t0 = time.perf_counter()
        fit = fit_nss(cb, dirty, init=prev)
        times.append(time.perf_counter() - t0)
        prev = fit.curve.params
    t0 = time.perf_counter()
    fit_nss(cb, dirty)
    cold = time.perf_counter() - t0
    return {"warm_start_fit": lat_summary(times), "cold_multistart_fit_ms": round(cold * 1e3, 2)}


def bench_service(sim) -> dict:
    from calibre.service.engine import ValuationService

    t0 = time.perf_counter()
    svc = ValuationService(sim.data)
    build = time.perf_counter() - t0
    try:  # measure the production serving configuration (absent in pre-optimisation commits)
        from calibre.service.api import pin_serving_threads

        pin_serving_threads(1)
    except ImportError:
        pass
    ids = [b["bond_id"] for b in svc.universe_summary()]
    rng = np.random.default_rng(1)
    single = []
    for _ in range(400):
        b = ids[rng.integers(len(ids))]
        t = time.perf_counter()
        svc.value_bonds([b])
        single.append(time.perf_counter() - t)
    batch = []
    for _ in range(10):
        t = time.perf_counter()
        svc.value_bonds(ids)
        batch.append(time.perf_counter() - t)
    uni = []
    for _ in range(30):
        t = time.perf_counter()
        svc.universe_summary()
        uni.append(time.perf_counter() - t)
    ing = []
    for _ in range(100):
        b = ids[rng.integers(len(ids))]
        p = svc.value_bonds([b])[0]["point"]["clean_price"]
        t = time.perf_counter()
        svc.ingest_trades([{"bond_id": b, "clean_price": p, "size_cr": 5}])
        ing.append(time.perf_counter() - t)
    t = time.perf_counter()
    svc.retrain(block=True)
    retrain = time.perf_counter() - t
    return {
        "engine_build_s": round(build, 2), "universe_bonds": len(ids),
        "single_valuation": lat_summary(single),
        "full_universe_batch": {**lat_summary(batch), "valuations_per_s": round(len(ids) / statistics.median(batch))},
        "universe_summary": lat_summary(uni),
        "trade_ingest": lat_summary(ing),
        "retrain_blocking_s": round(retrain, 2),
    }, svc


def bench_http(svc) -> dict:
    import httpx
    import uvicorn

    from calibre.service.api import create_app

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    app = create_app(lambda: svc, background=False)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}/api/v1"
    for _ in range(100):
        try:
            if httpx.get(base + "/health", timeout=2).json()["status"] == "ok":
                break
        except Exception:
            time.sleep(0.1)
    ids = [b["bond_id"] for b in svc.universe_summary()]
    rng = np.random.default_rng(2)
    out = {}
    with httpx.Client(timeout=10) as c:
        seq = []
        for _ in range(300):
            b = ids[rng.integers(len(ids))]
            t = time.perf_counter()
            r = c.get(f"{base}/bonds/{b}/valuation", params={"cashflows": "false"})
            seq.append(time.perf_counter() - t)
            assert r.status_code == 200
        out["sequential_get_valuation"] = lat_summary(seq)

    def worker(k):
        lat = []
        rr = np.random.default_rng(10 + k)
        with httpx.Client(timeout=10) as c:
            for _ in range(60):
                b = ids[rr.integers(len(ids))]
                t = time.perf_counter()
                c.get(f"{base}/bonds/{b}/valuation", params={"cashflows": "false"})
                lat.append(time.perf_counter() - t)
        return lat

    for conc in (4, 16):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(conc) as ex:
            lats = [x for part in ex.map(worker, range(conc)) for x in part]
        wall = time.perf_counter() - t0
        out[f"concurrent_{conc}_clients"] = {**lat_summary(lats), "throughput_rps": round(len(lats) / wall, 1)}
    server.should_exit = True
    th.join(timeout=5)
    return out


def main() -> None:
    sim = simulate(MarketConfig(seed=101, scenario="sector_shock"))
    res = {"environment": environment(), "dataset": {"bonds": len(sim.data.bonds), "prints": len(sim.data.trades)}}
    print("kernels...", flush=True)
    res["pricing_kernels"] = bench_kernels(sim)
    print("curve...", flush=True)
    res["nss_curve"] = bench_curve(sim)
    print("service...", flush=True)
    res["service_in_process"], svc = bench_service(sim)
    print("http...", flush=True)
    res["http"] = bench_http(svc)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "bench_engine.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
