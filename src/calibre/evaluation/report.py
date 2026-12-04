"""Human-readable rendering of backtest reports (console + Markdown)."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np

from ..inference.conformal import PRIMARY_METHOD

__all__ = ["console_summary", "markdown_summary", "write_report", "environment"]


def environment() -> dict:
    import os

    import numpy
    import scipy
    import sklearn

    return {
        "python": platform.python_version(), "platform": platform.platform(), "machine": platform.machine(),
        "cpu_count": os.cpu_count(), "numpy": numpy.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _f(v, d=3):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def console_summary(rep: dict) -> str:
    L = rep["engine_config"]["levels"]
    lines = [
        f"== scenario: {rep['scenario']}  (seed {rep['seed']}) ==",
        f"   {rep['scenario_description']}",
        f"   data: {rep['data']['n_bonds']} bonds, {rep['data']['n_issuers']} issuers, {rep['data']['n_days']} days, "
        f"{rep['data']['n_prints']} prints ({rep['data']['n_scored']} scored, {rep['data']['n_contaminated']} corrupted)",
        f"   runtime: {rep['timings_s'].get('wall_incl_simulation', rep['timings_s']['total'])}s  "
        f"(curves {rep['timings_s']['curves']}s, training {rep['timings_s']['training']}s, {rep['data']['n_snapshots']} snapshots)",
        f"   NSS curve fit RMSE: mean {_f(rep['curve_fit']['rmse_bp_mean'])} bp, max {_f(rep['curve_fit']['rmse_bp_max'])} bp",
        f"   print filter: recall {_f(rep['print_filter']['recall'])}, precision {_f(rep['print_filter']['precision'])}, "
        f"genuine rejected {100 * rep['print_filter']['genuine_rejected_rate']:.2f}%",
        "   point MAE vs latent fair value (bp):  "
        + ", ".join(f"{k} {_f(v['vs_fair_value']['mae'], 2)}" for k, v in rep["point_accuracy_prints"].items()),
    ]
    u = rep.get("universe_daily_mae_vs_fair_bp")
    if u:
        lines.append(
            "   all bonds every day, MAE vs fair (bp): "
            + ", ".join(f"{b} {_f(u[b]['calibre'], 2)} (matrix {_f(u[b]['matrix'], 2)})" for b in ("liquid", "semi", "illiquid"))
        )
        nt = u["never_traded_bonds"]
        if nt["n_bonds"]:
            lines.append(f"   never-traded bonds ({nt['n_bonds']}): CALIBRE {_f(nt['calibre'], 2)} bp vs matrix {_f(nt['matrix'], 2)} bp")
    lines.append("   interval coverage on genuine prints (nominal " + " / ".join(f"{x:g}" for x in L) + "):")
    for name, blk in rep["intervals"].items():
        g = blk["genuine_prints"]
        cov = " / ".join(_f(x["coverage"]) for x in g["levels"])
        w90 = next(x for x in g["levels"] if x["level"] == 0.9)["median_width_bp"]
        star = "*" if name == PRIMARY_METHOD else " "
        lines.append(f"    {star}{name:<14s} {cov}   median width@90 {_f(w90, 1)} bp")
    liq = rep["conditional_coverage_calibre"]["liquidity"]
    lines.append("   CALIBRE coverage@90 by liquidity: " + ", ".join(
        f"{k} {_f(next(x for x in v['levels'] if x['level'] == 0.9)['coverage'])} (n={v['n']})" for k, v in liq.items()))
    reg = rep.get("regime_coverage_90")
    if reg:
        lines.append("   coverage@90 around the regime event: " + "; ".join(
            f"{p}: CALIBRE {_f(v.get('calibre'))} vs no-ACI {_f(v.get('mondrian_norm'))}" for p, v in reg.items()))
    lines.append(f"   conformal p-value KS distance from U(0,1): {_f(rep['pvalue_uniformity_calibre']['ks'], 4)}")
    failed = [c["name"] for c in rep["invariants"] if not c["passed"]]
    lines.append(f"   invariants: {sum(c['passed'] for c in rep['invariants'])}/{len(rep['invariants'])} passed"
                 + (f"  FAILED: {failed}" if failed else ""))
    return "\n".join(lines)


def markdown_summary(reports: list[dict]) -> str:
    L = reports[0]["engine_config"]["levels"]
    out = ["# CALIBRE evaluation summary", "", f"Environment: `{json.dumps(environment())}`", ""]
    out += ["| scenario | seed | prints scored | MAE vs fair (CALIBRE / carry / matrix) bp | "
            + " | ".join(f"cov {x:g}" for x in L) + " | width@90 bp | invariants |",
            "|---|---|---|---|" + "---|" * len(L) + "---|---|"]
    for r in reports:
        pa = r["point_accuracy_prints"]
        g = r["intervals"][PRIMARY_METHOD]["genuine_prints"]
        w90 = next(x for x in g["levels"] if x["level"] == 0.9)["median_width_bp"]
        inv = sum(c["passed"] for c in r["invariants"])
        out.append(
            f"| {r['scenario']} | {r['seed']} | {r['data']['n_scored']} | "
            f"{_f(pa['calibre']['vs_fair_value']['mae'], 2)} / {_f(pa['carry_forward']['vs_fair_value']['mae'], 2)} / "
            f"{_f(pa['matrix']['vs_fair_value']['mae'], 2)} | "
            + " | ".join(_f(x["coverage"]) for x in g["levels"]) + f" | {_f(w90, 1)} | {inv}/{len(r['invariants'])} |"
        )
    return "\n".join(out) + "\n"


def write_report(rep: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{rep['scenario']}_seed{rep['seed']}.json"
    p.write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return p
