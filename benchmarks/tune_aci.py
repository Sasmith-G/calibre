"""Select the ACI step size gamma on TUNING seeds (disjoint from benchmark seeds).

Usage: python benchmarks/tune_aci.py  -> writes benchmarks/results/tune_aci.json
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from calibre.inference.conformal import METHODS
from calibre.inference.pipeline import StreamingPipeline
from calibre.market.simulator import MarketConfig, simulate

TUNING_SEEDS = (1, 2, 3)
GAMMAS = (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01)
SCENARIOS = ("sector_shock", "combined_stress")


def main() -> None:
    base = METHODS["calibre"]
    variants = [replace(base, name=f"g{g:g}", gamma=g) for g in GAMMAS]
    rows = []
    for sc in SCENARIOS:
        for seed in TUNING_SEEDS:
            sim = simulate(MarketConfig(seed=seed, scenario=sc))
            res = StreamingPipeline(sim.data, methods=variants).run()
            contam = sim.truth.trade_contaminated.reindex(res.obs.trade_id).to_numpy(dtype=bool)
            y = res.obs.spread_bp
            m = res.predicted & ~contam & np.isfinite(y)
            sw = sim.truth.shock_window
            ev = m & (res.obs.day_idx >= sw[0]) & (res.obs.day_idx <= sw[1])
            for v in variants:
                lo, hi = res.lo[v.name][:, 2], res.hi[v.name][:, 2]  # 90% level
                hit = (lo <= y) & (y <= hi)
                w = (hi - lo)[m]
                rows.append({
                    "scenario": sc, "seed": seed, "gamma": v.gamma,
                    "cov90": float(hit[m].mean()), "cov90_event": float(hit[ev].mean()),
                    "cov90_illiquid": float(hit[m & (res.liq_bucket == 2)].mean()),
                    "median_width90": float(np.median(w[np.isfinite(w)])),
                    "unbounded_any_level": int((~np.isfinite(res.hi[v.name][m])).any(axis=1).sum()),
                })
                print(rows[-1], flush=True)
    summary = {}
    for g in GAMMAS:
        sel = [r for r in rows if r["gamma"] == g]
        summary[str(g)] = {k: float(np.mean([r[k] for r in sel])) for k in
                           ("cov90", "cov90_event", "cov90_illiquid", "median_width90", "unbounded_any_level")}
        summary[str(g)]["worst_abs_dev_event"] = float(max(abs(r["cov90_event"] - 0.9) for r in sel))
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "tune_aci.json").write_text(json.dumps({"tuning_seeds": TUNING_SEEDS, "rows": rows, "summary": summary}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.exit(main())
