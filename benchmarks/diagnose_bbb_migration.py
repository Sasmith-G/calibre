"""Diagnose residual BBB under-coverage on TUNING seeds: split BBB prints by recent rating migration.

    python benchmarks/diagnose_bbb_migration.py .   (prints one line per scenario/seed)
"""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1] + "/src")
from calibre.inference.pipeline import StreamingPipeline  # noqa: E402
from calibre.inference.state import FEATURES, band_of_notch  # noqa: E402
from calibre.market.simulator import MarketConfig, simulate  # noqa: E402

for scenario in ("sector_shock", "base"):
    for seed in (1, 2):
        sim = simulate(MarketConfig(seed=seed, scenario=scenario))
        res = StreamingPipeline(sim.data, methods=["calibre"]).run()
        contam = sim.truth.trade_contaminated.reindex(res.obs.trade_id).to_numpy(dtype=bool)
        y = res.obs.spread_bp
        m = res.predicted & ~contam & np.isfinite(y)
        j = 2
        hit = (res.lo["calibre"][:, j] <= y) & (y <= res.hi["calibre"][:, j])
        bbb = m & (band_of_notch(res.notch) == 3)
        nc = res.X[:, FEATURES.index("notch_change")]
        dra = res.X[:, FEATURES.index("days_since_rating_action")]
        migrated = bbb & ((np.nan_to_num(nc, nan=0.0) != 0) | (np.isfinite(dra) & (dra < 60)))
        stable = bbb & ~migrated
        z = np.abs(y - res.yhat) / res.sigma
        print(f"{scenario} seed{seed}: BBB n={bbb.sum()} cov90={hit[bbb].mean():.3f} | "
              f"recently migrated n={migrated.sum()} cov90={hit[migrated].mean() if migrated.any() else float('nan'):.3f} "
              f"| stable n={stable.sum()} cov90={hit[stable].mean() if stable.any() else float('nan'):.3f} "
              f"| median |r|/sigma BBB={np.median(z[bbb]):.2f} vs all={np.median(z[m]):.2f}")
