"""Validate a calibration design change on TUNING seeds before touching hold-out seeds.

Prints 90% coverage by rating band and liquidity bucket for the production method.

    PYTHONPATH=src python benchmarks/validate_conditional.py base,fat_tails,sector_shock 1,2,3 [min_group_size]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from calibre.evaluation.backtest import run_backtest
from calibre.inference.config import EngineConfig


def main() -> None:
    scenarios = sys.argv[1].split(",") if len(sys.argv) > 1 else ["base", "fat_tails", "sector_shock"]
    seeds = [int(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 3]
    min_group = int(sys.argv[3]) if len(sys.argv) > 3 else EngineConfig().min_group_size
    rows = []
    for sc in scenarios:
        for seed in seeds:
            rep, _, _ = run_backtest(sc, seed, cfg=EngineConfig(min_group_size=min_group), value_universe=False)
            c = rep["conditional_coverage_calibre"]
            cov90 = lambda blk: next(x for x in blk["levels"] if x["level"] == 0.9)["coverage"]  # noqa: E731
            row = {"scenario": sc, "seed": seed,
                   "overall": cov90(rep["intervals"]["calibre"]["genuine_prints"]),
                   "rating": {k: round(cov90(v), 4) for k, v in c["rating_band"].items()},
                   "liquidity": {k: round(cov90(v), 4) for k, v in c["liquidity"].items()},
                   "n_rating": {k: v["n"] for k, v in c["rating_band"].items()}}
            rows.append(row)
            print(json.dumps(row), flush=True)
    out = Path(__file__).parent / "results" / f"validate_conditional_min{min_group}.json"
    out.write_text(json.dumps({"tuning_seeds": seeds, "min_group_size": min_group, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
