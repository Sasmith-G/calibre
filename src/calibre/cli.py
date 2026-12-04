"""Command-line entry point: ``calibre <command>``.

    calibre demo                       one-command end-to-end run (default container command)
    calibre evaluate --scenario S      walk-forward backtest vs simulator ground truth
    calibre simulate --out DIR         write a synthetic market to CSV
    calibre serve [--data DIR]         API + web UI on :8000
    calibre value --data DIR --bond ID value one bond from a data directory
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__


def _cmd_simulate(a) -> int:
    from .market.simulator import MarketConfig, simulate

    sim = simulate(MarketConfig(seed=a.seed, scenario=a.scenario, n_days=a.days, n_issuers=a.issuers))
    sim.data.save(a.out)
    print(f"wrote {len(sim.data.trades)} prints, {len(sim.data.bonds)} bonds to {a.out}")
    return 0


def _cmd_evaluate(a) -> int:
    from .evaluation.backtest import run_backtest
    from .evaluation.report import console_summary, environment, markdown_summary, write_report

    out = Path(a.out)
    if a.data:
        return _evaluate_user_data(a, out)
    reports, ok = [], True
    scenarios = [s.strip() for s in a.scenario.split(",") if s.strip()]
    seeds = [int(s) for s in str(a.seed).split(",")]
    for sc in scenarios:
        for seed in seeds:
            rep, _, _ = run_backtest(sc, seed, n_days=a.days, n_issuers=a.issuers)
            rep["environment"] = environment()
            write_report(rep, out)
            print(console_summary(rep), flush=True)
            reports.append(rep)
            ok &= rep["passed"]
    (out / "SUMMARY.md").write_text(markdown_summary(reports))
    print(f"\nreports written to {out.resolve()}")
    print("RESULT:", "PASS - all enforced invariants hold" if ok else "FAIL - see invariants above")
    return 0 if ok else 1


def _evaluate_user_data(a, out: Path) -> int:
    """Bring-your-own-data: walk-forward + prequential calibration (no ground truth needed)."""
    from .evaluation.prequential import prequential_report
    from .evaluation.report import environment
    from .inference.pipeline import StreamingPipeline
    from .market.data import MarketData

    data = MarketData.load(a.data)
    t0 = time.perf_counter()
    res = StreamingPipeline(data).run()
    rep = prequential_report(res)
    rep["environment"] = environment()
    rep["wall_seconds"] = round(time.perf_counter() - t0, 2)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prequential.json").write_text(json.dumps(rep, indent=1))
    lv = rep["levels"]
    print(f"prequential calibration on {a.data}: {rep['n']} prints scored walk-forward ({rep['wall_seconds']}s)")
    for name, m in rep["methods"].items():
        print(f"  {name:<14s} " + " / ".join(f"{c:.3f}" for c in m["coverage"]) + f"   (nominal {' / '.join(map(str, lv))})")
    for b, m in rep["by_liquidity"].items():
        if m["coverage"]:
            print(f"  calibre[{b}] n={m['n']}: " + " / ".join(f"{c:.3f}" for c in m["coverage"]))
    j = lv.index(0.9) if 0.9 in lv else 0
    cov = rep["methods"]["calibre"]["coverage"][j]
    ok = abs(cov - 0.9) <= 0.03
    print("RESULT:", "PASS" if ok else "FAIL", f"(coverage@90 = {cov:.3f})")
    return 0 if ok else 1


def _cmd_demo(a) -> int:
    t0 = time.perf_counter()
    print(f"CALIBRE {__version__} - end-to-end demo: simulate -> fit curves -> walk-forward valuation -> "
          "conformal calibration -> score vs ground truth\n", flush=True)
    a.scenario = a.scenarios
    rc = _cmd_evaluate(a)
    print(f"total wall time {time.perf_counter() - t0:.1f}s")
    return rc


def _cmd_serve(a) -> int:
    import os

    import uvicorn

    if a.data:
        os.environ["CALIBRE_DATA"] = a.data
    os.environ.setdefault("CALIBRE_SCENARIO", a.scenario)
    os.environ.setdefault("CALIBRE_SEED", str(a.seed))
    from .service.api import create_app

    uvicorn.run(create_app(), host=a.host, port=a.port, log_level="info")
    return 0


def _cmd_value(a) -> int:
    from .market.data import MarketData
    from .service.engine import ValuationService

    svc = ValuationService(MarketData.load(a.data))
    print(json.dumps(svc.value_bonds(a.bond, cashflows=False), indent=1))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="calibre", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate", help="write a synthetic market to CSV")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--scenario", default="base")
    s.add_argument("--days", type=int, default=250)
    s.add_argument("--issuers", type=int, default=140)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=_cmd_simulate)

    e = sub.add_parser("evaluate", help="walk-forward backtest against simulator ground truth")
    e.add_argument("--scenario", default="base", help="comma-separated scenario names")
    e.add_argument("--seed", default="101", help="comma-separated seeds")
    e.add_argument("--days", type=int, default=250)
    e.add_argument("--issuers", type=int, default=140)
    e.add_argument("--out", default="reports/runs")
    e.add_argument("--data", default=None, help="evaluate on your own data directory (prequential, no truth needed)")
    e.set_defaults(fn=_cmd_evaluate)

    d = sub.add_parser("demo", help="one-command end-to-end run")
    d.add_argument("--scenarios", default="sector_shock",
                   help="default: the most informative scenario (regime break + downgrades) to fit the 3-minute budget")
    d.add_argument("--seed", default="101")
    d.add_argument("--days", type=int, default=250)
    d.add_argument("--issuers", type=int, default=140)
    d.add_argument("--out", default="reports/runs")
    d.set_defaults(fn=_cmd_demo, data=None)

    v = sub.add_parser("serve", help="run the API + web UI")
    v.add_argument("--host", default="0.0.0.0")
    v.add_argument("--port", type=int, default=8000)
    v.add_argument("--data", default=None, help="data directory (default: simulate)")
    v.add_argument("--scenario", default="sector_shock")
    v.add_argument("--seed", type=int, default=7)
    v.set_defaults(fn=_cmd_serve)

    q = sub.add_parser("value", help="value bonds from a data directory")
    q.add_argument("--data", required=True)
    q.add_argument("--bond", action="append", required=True)
    q.set_defaults(fn=_cmd_value)

    a = p.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
