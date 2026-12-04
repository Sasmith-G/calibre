"""Ground-truth market simulator for an Indian-style corporate bond market.

Why simulate? Calibration ("do 90% intervals contain the outcome 90% of the
time?") can only be *measured* against outcomes, and accuracy for bonds that
never trade can only be measured against a known fair value. The simulator
provides both, while the engine sees nothing but prices.

Data-generating process (Z-spread over the sovereign NSS curve, bp):

    s*(b,t) = base(notch) + sector(k) + slope(notch)*ln(1+T) + seniority
            + liq_premium*(1 - liquidity_b) + u_i(t)
            + beta(notch) * (G(t) + M_k(t) + Shock_k(t))

    observed = s*(b,t) + sigma(b,t) * t_nu            (heteroscedastic, heavy-tailed)

* u_i(t): latent issuer effect (mean-reverting random walk) - NOT observable.
* G, M_k: global and sector credit factors (random walks).
* Shock_k: scenario regime events (e.g. an IL&FS-style NBFC sector blow-out).
* Ratings migrate (downgrades more likely inside a stressed sector).
* A fraction of prints are corrupted (fat-finger price errors).

None of the latent terms, nor this functional form, is visible to the engine:
it observes term sheets, public ratings, G-sec quotes and trade prints only.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from ..pricing.bond import Bond
from ..pricing.calendar import BusinessCalendar
from ..pricing.cashflows import build_batch
from ..pricing.curve import nss_zero
from ..pricing.daycount import DayCount
from ..pricing.kernels import price_from_zspread
from .data import MarketData, format_amortization
from .reference import (
    N_NOTCHES,
    RATINGS,
    SECTORS,
    SENIORITIES,
    indian_market_holidays,
)

__all__ = ["ScenarioSpec", "SCENARIOS", "MarketConfig", "MarketTruth", "SimulationResult", "simulate"]


# --------------------------------------------------------------------------- scenarios


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    description: str
    sector_shock: tuple[str, float, float, float] | None = None  # (sector, day_frac, size_bp, half-life days)
    rate_shock: tuple[float, float, float] | None = None  # (day_frac, level_bp, slope_bp)
    noise_df: float = 4.0
    contamination: float = 0.004
    intensity_mult: float = 1.0
    late_issuer_frac: float = 0.0  # issuers whose bonds first trade late in the sample
    downgrade_mult: float = 1.0


SCENARIOS: dict[str, ScenarioSpec] = {
    s.name: s
    for s in [
        ScenarioSpec("base", "Calm market: diffusive credit and rates factors."),
        ScenarioSpec(
            "sector_shock",
            "IL&FS-style NBFC blow-out: +220bp sector jump at 55% of the sample, "
            "40-day half-life decay, elevated downgrades.",
            sector_shock=("NBFC", 0.55, 220.0, 40.0),
            downgrade_mult=4.0,
        ),
        ScenarioSpec(
            "rate_shock",
            "Sovereign curve shock: +125bp level and +40bp steepening over 5 days.",
            rate_shock=(0.5, 125.0, 40.0),
        ),
        ScenarioSpec("fat_tails", "Microstructure noise with Student-t(2.5) tails.", noise_df=2.5),
        ScenarioSpec("contaminated", "3% of prints are fat-finger errors.", contamination=0.03),
        ScenarioSpec("sparse", "Trading intensity cut by 4x: almost everything is illiquid.", intensity_mult=0.25),
        ScenarioSpec(
            "new_issuers",
            "20% of issuers are first-time issuers with no trading history before 60% of the sample.",
            late_issuer_frac=0.2,
        ),
        ScenarioSpec(
            "combined_stress",
            "Sector shock + rate shock + fat tails + 2% contamination + half liquidity.",
            sector_shock=("NBFC", 0.5, 250.0, 30.0),
            rate_shock=(0.7, 100.0, 30.0),
            noise_df=3.0,
            contamination=0.02,
            intensity_mult=0.5,
            downgrade_mult=4.0,
        ),
    ]
}


@dataclass(frozen=True)
class MarketConfig:
    seed: int = 7
    scenario: str = "base"
    start: dt.date = dt.date(2025, 1, 1)
    n_days: int = 250
    n_issuers: int = 140
    base_intensity: float = 0.0035  # trades/day for the least liquid bond
    overrides: dict = field(default_factory=dict)

    @property
    def spec(self) -> ScenarioSpec:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {self.scenario!r}; choose from {sorted(SCENARIOS)}")
        spec = SCENARIOS[self.scenario]
        return replace(spec, **self.overrides) if self.overrides else spec


@dataclass
class MarketTruth:
    """Evaluation-only ground truth. Never passed to the engine."""

    trade_true_spread: pd.Series  # trade_id -> latent fair Z-spread (bp)
    trade_contaminated: pd.Series  # trade_id -> bool
    fair_spread: np.ndarray  # (n_bonds, n_days) latent fair Z-spread (bp)
    bond_ids: list[str]
    days: np.ndarray
    true_curves: np.ndarray  # (n_days, 6) NSS params
    shock_window: tuple[int, int] | None  # day indices of the regime event, if any


@dataclass
class SimulationResult:
    data: MarketData
    truth: MarketTruth
    config: MarketConfig


# --------------------------------------------------------------------------- structural constants

_SECTOR_EFFECT = {"PSU": -22.0, "BANK": 0.0, "NBFC": 45.0, "HFC": 35.0, "INFRA": 25.0, "MFG": 10.0, "POWER": 15.0}
_SECTOR_LIQ = {"PSU": 0.6, "BANK": 0.5, "NBFC": 0.1, "HFC": 0.0, "INFRA": -0.2, "MFG": -0.3, "POWER": -0.1}
_SECTOR_WEIGHTS = {"PSU": 0.12, "BANK": 0.12, "NBFC": 0.22, "HFC": 0.12, "INFRA": 0.14, "MFG": 0.18, "POWER": 0.10}
_SECTOR_NOTCH_MEAN = {"PSU": 1.3, "BANK": 2.2, "NBFC": 4.8, "HFC": 4.2, "INFRA": 4.5, "MFG": 5.0, "POWER": 4.6}
_SENIORITY_EFFECT = {"SECURED": -15.0, "UNSECURED": 0.0, "SUBORDINATED": 90.0}
_TENORS = np.array([1, 2, 3, 5, 7, 10, 15])
_TENOR_W = np.array([0.08, 0.14, 0.24, 0.24, 0.12, 0.12, 0.06])
_GSEC_TENORS = [0.5, 1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 15, 20, 30]
_CURVE0 = np.array([0.0715, -0.0120, -0.0150, 0.0100, 1.4, 10.0])


def _base_spread(notch):
    n = np.asarray(notch, dtype=np.float64) - 1.0
    return 55.0 + 22.0 * n + 6.0 * n**2


def _slope(notch):
    return 8.0 + 4.0 * np.asarray(notch, dtype=np.float64)


def _beta(notch):
    return 0.6 + 0.12 * np.asarray(notch, dtype=np.float64)


# --------------------------------------------------------------------------- simulation


def simulate(config: MarketConfig | None = None) -> SimulationResult:
    config = config or MarketConfig()
    spec = config.spec
    rng = np.random.default_rng(config.seed)
    holidays = indian_market_holidays(config.start.year - 1, config.start.year + 40)
    cal = BusinessCalendar(holidays)
    days = cal.business_day_range(np.datetime64(config.start), config.n_days)
    D = days.shape[0]
    start_date = pd.Timestamp(days[0]).date()
    end_date = pd.Timestamp(days[-1]).date()

    # ---------------- issuers
    sectors = rng.choice(SECTORS, size=config.n_issuers, p=[_SECTOR_WEIGHTS[s] for s in SECTORS])
    notch0 = np.array(
        [int(np.clip(round(_SECTOR_NOTCH_MEAN[s] + rng.normal(0, 1.6)), 1, N_NOTCHES)) for s in sectors]
    )
    issuer_ids = [f"ISS{i:04d}" for i in range(config.n_issuers)]
    u0 = rng.normal(0.0, 8.0 + 5.0 * notch0)

    # rating paths with migration
    notch_path = np.empty((config.n_issuers, D), dtype=np.int64)
    notch_path[:, 0] = notch0
    shock = spec.sector_shock
    shock_day = int(shock[1] * D) if shock else None
    actions = []
    for t in range(1, D):
        cur = notch_path[:, t - 1].copy()
        p_down = np.full(config.n_issuers, 1.0 / (5 * 250)) * (0.6 + 0.08 * cur)
        if shock and t >= shock_day:
            p_down = np.where(sectors == shock[0], p_down * spec.downgrade_mult, p_down)
        p_up = np.full(config.n_issuers, 1.0 / (10 * 250))
        r = rng.random(config.n_issuers)
        down = r < p_down
        up = (~down) & (r < p_down + p_up)
        step = np.where(rng.random(config.n_issuers) < 0.2, 2, 1)
        cur = np.clip(cur + down * step - up, 1, N_NOTCHES)
        changed = cur != notch_path[:, t - 1]
        for i in np.flatnonzero(changed):
            actions.append((pd.Timestamp(days[t]).date(), issuer_ids[i], RATINGS[cur[i] - 1]))
        notch_path[:, t] = cur

    late_issuers = np.zeros(config.n_issuers, dtype=bool)
    if spec.late_issuer_frac > 0:
        k = int(round(spec.late_issuer_frac * config.n_issuers))
        late_issuers[rng.choice(config.n_issuers, size=k, replace=False)] = True

    # ---------------- bonds
    bond_rows, bonds, b_issuer = [], [], []
    for i in range(config.n_issuers):
        lam = 3.5 if sectors[i] in ("PSU", "BANK") else 2.2
        n_b = int(np.clip(1 + rng.poisson(lam), 1, 10))
        for j in range(n_b):
            tenor = int(rng.choice(_TENORS, p=_TENOR_W))
            min_mat = end_date + dt.timedelta(days=45)
            latest_issue = start_date - dt.timedelta(days=10)
            earliest_issue = max(min_mat - dt.timedelta(days=int(tenor * 365.25)), start_date - dt.timedelta(days=6 * 365))
            if earliest_issue > latest_issue:
                earliest_issue = latest_issue - dt.timedelta(days=30)
            span = (latest_issue - earliest_issue).days
            issue = earliest_issue + dt.timedelta(days=int(rng.integers(0, max(span, 1))))
            maturity = issue + dt.timedelta(days=int(round(tenor * 365.25)))
            if maturity <= min_mat:
                maturity = min_mat + dt.timedelta(days=int(rng.integers(0, 400)))
            fr = int(rng.choice([1, 2, 4, 0], p=[0.68, 0.22, 0.07, 0.03]))
            dc = str(rng.choice(
                [DayCount.ACT_ACT_ISDA.value, DayCount.ACT_365F.value, DayCount.THIRTY_360.value],
                p=[0.8, 0.1, 0.1],
            ))
            sub_p = 0.3 if sectors[i] in ("BANK", "NBFC") else 0.05
            sen = rng.choice(SENIORITIES, p=[0.47 * (1 - sub_p), 0.53 * (1 - sub_p), sub_p])
            size = float(np.round(np.exp(rng.normal(np.log(350 if sectors[i] in ("PSU", "BANK") else 180), 0.8)), 1))
            approx_y = 0.068 + 1e-4 * (_base_spread(notch0[i]) + _SECTOR_EFFECT[sectors[i]])
            cpn = 0.0 if fr == 0 else float(np.round((approx_y + rng.normal(0, 0.004)) * 400) / 400)
            bid = f"SIM{i:04d}B{j:02d}"
            bond = Bond(bid, issue, maturity, cpn, fr, DayCount(dc), calendar=cal)
            amort = ()
            if fr == 1 and tenor >= 5 and sectors[i] in ("INFRA", "POWER") and rng.random() < 0.4:
                ends = [pd.Timestamp(x).date() for x in bond.schedule.acc_end[-3:]]
                amort = ((ends[0], 30.0), (ends[1], 30.0), (ends[2], 40.0))
                bond = Bond(bid, issue, maturity, cpn, fr, DayCount(dc), amortization=amort, calendar=cal)
            bonds.append(bond)
            b_issuer.append(i)
            bond_rows.append(
                dict(bond_id=bid, issuer_id=issuer_ids[i], issue_date=issue, maturity_date=maturity,
                     coupon=cpn, freq=fr, day_count=dc, seniority=str(sen), issue_size_cr=size,
                     amortization=format_amortization(amort))
            )
    b_issuer = np.array(b_issuer)
    NB = len(bonds)
    sizes = np.array([r["issue_size_cr"] for r in bond_rows])
    seniority = np.array([r["seniority"] for r in bond_rows])
    bond_sector = sectors[b_issuer]
    age_years = np.array([(start_date - r["issue_date"]).days / 365.25 for r in bond_rows])

    # liquidity score in (0,1): size, rating, sector, recency of issue
    zsize = (np.log(sizes) - np.log(sizes).mean()) / np.log(sizes).std()
    logit = (
        0.9 * zsize - 0.22 * (notch0[b_issuer] - 3) + np.array([_SECTOR_LIQ[s] for s in bond_sector])
        + 0.6 * (age_years < 1.0) + rng.normal(0, 0.7, NB) - 0.3
    )
    liquidity = 1.0 / (1.0 + np.exp(-logit))
    intensity = config.base_intensity * np.exp(6.2 * liquidity) * spec.intensity_mult

    # ---------------- sovereign curve dynamics
    curves = np.empty((D, 6))
    curves[0] = _CURVE0
    vols = np.array([1.6e-4, 2.5e-4, 3.5e-4, 3.0e-4])
    kappa = 0.01
    for t in range(1, D):
        prev = curves[t - 1].copy()
        prev[:4] += kappa * (_CURVE0[:4] - prev[:4]) + rng.normal(0, vols)
        curves[t] = prev
    if spec.rate_shock:
        d0 = int(spec.rate_shock[0] * D)
        lvl, slope = spec.rate_shock[1] * 1e-4, spec.rate_shock[2] * 1e-4
        for t in range(d0, D):
            ramp = min(1.0, (t - d0 + 1) / 5.0)
            curves[t, 0] += lvl * ramp
            curves[t, 1] -= slope * ramp  # more negative short loading => steeper

    # ---------------- credit factors and latent issuer effects
    G = np.cumsum(rng.normal(0, 0.9, D))
    M = np.cumsum(rng.normal(0, 1.3, (len(SECTORS), D)), axis=1)
    sec_idx = {s: k for k, s in enumerate(SECTORS)}
    S = np.zeros((len(SECTORS), D))
    shock_window = None
    if shock:
        k = sec_idx[shock[0]]
        size_bp, hl = shock[2], shock[3]
        for t in range(shock_day, D):
            ramp = min(1.0, (t - shock_day + 1) / 3.0)
            decay = 0.5 ** (max(0, t - shock_day - 3) / hl)
            S[k, t] = size_bp * ramp * decay
        shock_window = (shock_day, min(D - 1, shock_day + int(hl)))
    u = np.empty((config.n_issuers, D))
    u[:, 0] = u0
    for t in range(1, D):
        u[:, t] = u[:, t - 1] + 0.02 * (u0 - u[:, t - 1]) + rng.normal(0, 0.6 * np.sqrt(notch0))

    # ---------------- latent fair spread matrix (NB x D)
    day_dates = days.astype("datetime64[D]")
    mats = np.array([np.datetime64(r["maturity_date"]) for r in bond_rows])
    T_rem = np.maximum((mats[:, None] - day_dates[None, :]).astype(np.int64) / 365.25, 0.01)
    notch_bd = notch_path[b_issuer]  # (NB, D)
    sec_codes = np.array([sec_idx[s] for s in bond_sector])
    fair = (
        _base_spread(notch_bd)
        + np.array([_SECTOR_EFFECT[s] for s in bond_sector])[:, None]
        + _slope(notch_bd) * np.log1p(T_rem)
        + np.array([_SENIORITY_EFFECT[s] for s in seniority])[:, None]
        + 35.0 * (1.0 - liquidity)[:, None]
        + u[b_issuer]
        + _beta(notch_bd) * (G[None, :] + M[sec_codes] + S[sec_codes])
    )
    fair = np.maximum(fair, 5.0)

    # ---------------- trades
    t_rows = []
    late_cut = int(0.6 * D)
    for t in range(D):
        lam_t = intensity.copy()
        if shock and t >= shock_day:
            lam_t = np.where(sec_codes == sec_idx[shock[0]], lam_t * 1.6, lam_t)
        n = np.minimum(rng.poisson(lam_t), 6)
        if spec.late_issuer_frac > 0 and t < late_cut:
            n = np.where(late_issuers[b_issuer], 0, n)
        for b in np.flatnonzero(n):
            for _ in range(n[b]):
                t_rows.append((t, b))
    t_day = np.array([r[0] for r in t_rows], dtype=np.int64)
    t_bond = np.array([r[1] for r in t_rows], dtype=np.int64)
    NT = t_day.shape[0]
    retail = rng.random(NT) < 0.3
    size_cr = np.where(retail, np.round(rng.uniform(0.05, 1.0, NT), 2), np.round(np.exp(rng.normal(np.log(15), 0.9, NT)), 1))
    size_cr = np.maximum(size_cr, 0.01)
    t_notch = notch_bd[t_bond, t_day]
    t_T = T_rem[t_bond, t_day]
    sigma = (2.0 + 1.0 * t_notch + 5.0 / np.sqrt(np.maximum(t_T, 0.25))) * np.where(retail, 1.7, 1.0)
    nu = spec.noise_df
    tdraw = rng.standard_t(nu, NT)
    if nu > 2:
        tdraw = tdraw / np.sqrt(nu / (nu - 2))
    true_s = fair[t_bond, t_day]
    obs_s = true_s + sigma * tdraw

    trade_dates = day_dates[t_day]
    settles = cal.add_business_days(trade_dates, 1)
    scheds = [bonds[b].schedule for b in t_bond]
    cb = build_batch(scheds, settles)
    zero = nss_zero(cb.times, curves[t_day])
    dirty = price_from_zspread(cb, zero, obs_s * 1e-4)
    clean = np.round(dirty - cb.accrued, 4)
    contaminated = rng.random(NT) < spec.contamination
    if contaminated.any():
        k = int(contaminated.sum())
        mag = rng.uniform(1.5, 8.0, k) * rng.choice([-1, 1], k)
        clean = clean.copy()
        clean[contaminated] = np.round(clean[contaminated] + mag, 4)
    trade_ids = [f"T{n:07d}" for n in range(NT)]
    trades = pd.DataFrame(
        dict(trade_id=trade_ids, date=[pd.Timestamp(d).date() for d in trade_dates],
             bond_id=[bonds[b].bond_id for b in t_bond], clean_price=clean, size_cr=size_cr)
    )

    # ---------------- G-sec benchmarks & quotes
    g_rows, g_bonds = [], []
    for k, tenor in enumerate(_GSEC_TENORS):
        mat = start_date + dt.timedelta(days=int(tenor * 365.25) + 60 + 11 * k)
        iss = mat - dt.timedelta(days=int(max(tenor, 2) * 365.25) + 365)
        cpn = float(np.round(nss_zero(np.array([tenor]), _CURVE0)[0] * 400) / 400)
        b = Bond(f"GS{k:02d}", iss, mat, cpn, 2, DayCount.THIRTY_360, calendar=cal)
        g_bonds.append(b)
        g_rows.append(dict(bond_id=b.bond_id, issue_date=iss, maturity_date=mat, coupon=cpn, freq=2,
                           day_count=DayCount.THIRTY_360.value))
    G_N = len(g_bonds)
    q_day = np.repeat(np.arange(D), G_N)
    q_bond = np.tile(np.arange(G_N), D)
    q_settle = cal.add_business_days(day_dates[q_day], 1)
    gcb = build_batch([g_bonds[j].schedule for j in q_bond], q_settle)
    gzero = nss_zero(gcb.times, curves[q_day])
    gdirty = price_from_zspread(gcb, gzero, rng.normal(0, 0.25e-4, q_day.shape[0]))
    gclean = np.round(gdirty - gcb.accrued, 4)
    gquotes = pd.DataFrame(
        dict(date=[pd.Timestamp(d).date() for d in day_dates[q_day]],
             bond_id=[g_bonds[j].bond_id for j in q_bond], clean_price=gclean)
    )

    issuers = pd.DataFrame(
        dict(issuer_id=issuer_ids, name=[f"{s} Issuer {i:03d}" for i, s in enumerate(sectors)],
             sector=sectors, rating=[RATINGS[n - 1] for n in notch0])
    )
    rating_actions = pd.DataFrame(actions, columns=["date", "issuer_id", "rating"])
    data = MarketData(
        issuers=issuers, rating_actions=rating_actions, bonds=pd.DataFrame(bond_rows),
        gsec_bonds=pd.DataFrame(g_rows), gsec_quotes=gquotes, trades=trades,
        holidays=holidays, settlement_lag=1, source=f"simulator:{config.scenario}:seed={config.seed}",
    )
    truth = MarketTruth(
        trade_true_spread=pd.Series(true_s, index=trade_ids),
        trade_contaminated=pd.Series(contaminated, index=trade_ids),
        fair_spread=fair, bond_ids=[b.bond_id for b in bonds], days=day_dates,
        true_curves=curves, shock_window=shock_window,
    )
    return SimulationResult(data=data, truth=truth, config=config)
