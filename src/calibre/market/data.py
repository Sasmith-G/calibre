"""Engine-facing market data: schema, validation and CSV persistence.

The same loader serves simulator output and user-supplied data, so the engine
can be run on out-of-sample data that it has never seen without code changes.

Files (one directory):
    meta.json            calendar holidays and settlement lag
    issuers.csv          issuer_id, name, sector, rating
    rating_actions.csv   date, issuer_id, rating            (optional)
    bonds.csv            bond_id, issuer_id, issue_date, maturity_date, coupon,
                         freq, day_count, seniority, issue_size_cr, amortization
    gsec_bonds.csv       bond_id, issue_date, maturity_date, coupon, freq, day_count
    gsec_quotes.csv      date, bond_id, clean_price
    trades.csv           trade_id, date, bond_id, clean_price, size_cr
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..pricing.bond import ALLOWED_FREQUENCIES, Bond
from ..pricing.calendar import BusinessCalendar
from ..pricing.daycount import DayCount
from .reference import NOTCH, SECTORS, SENIORITIES

__all__ = ["MarketData", "DataValidationError", "parse_amortization", "format_amortization"]


class DataValidationError(ValueError):
    """Raised with an actionable message when input data violates the schema."""


_REQUIRED = {
    "issuers": ["issuer_id", "name", "sector", "rating"],
    "rating_actions": ["date", "issuer_id", "rating"],
    "bonds": ["bond_id", "issuer_id", "issue_date", "maturity_date", "coupon", "freq",
              "day_count", "seniority", "issue_size_cr", "amortization"],
    "gsec_bonds": ["bond_id", "issue_date", "maturity_date", "coupon", "freq", "day_count"],
    "gsec_quotes": ["date", "bond_id", "clean_price"],
    "trades": ["trade_id", "date", "bond_id", "clean_price", "size_cr"],
}
_DATE_COLS = {"issue_date", "maturity_date", "date"}


def parse_amortization(s) -> tuple[tuple[dt.date, float], ...]:
    if s is None or (isinstance(s, float) and np.isnan(s)) or str(s).strip() == "":
        return ()
    out = []
    for part in str(s).split("|"):
        d, p = part.split(":")
        out.append((dt.date.fromisoformat(d.strip()), float(p)))
    return tuple(out)


def format_amortization(am) -> str:
    return "|".join(f"{d.isoformat()}:{p:g}" for d, p in am)


def _to_date(x) -> dt.date:
    return pd.Timestamp(x).date()


@dataclass
class MarketData:
    issuers: pd.DataFrame
    rating_actions: pd.DataFrame
    bonds: pd.DataFrame
    gsec_bonds: pd.DataFrame
    gsec_quotes: pd.DataFrame
    trades: pd.DataFrame
    holidays: list[dt.date] = field(default_factory=list)
    settlement_lag: int = 1
    source: str = "user"

    def __post_init__(self) -> None:
        self.calendar = BusinessCalendar(self.holidays)
        self.validate()
        self.issuers = self.issuers.reset_index(drop=True)
        self.bonds = self.bonds.reset_index(drop=True)
        self.trades = self.trades.sort_values(["date", "trade_id"], kind="stable").reset_index(drop=True)
        self.gsec_quotes = self.gsec_quotes.sort_values(["date", "bond_id"]).reset_index(drop=True)
        self.days = np.array(sorted(self.gsec_quotes["date"].unique()), dtype="datetime64[D]")
        self.day_index = {d: i for i, d in enumerate(self.days)}

    # ------------------------------------------------------------------ validation
    def validate(self) -> None:
        for name, cols in _REQUIRED.items():
            df = getattr(self, name)
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise DataValidationError(f"{name}: missing columns {missing}")
            for c in cols:
                if c in _DATE_COLS:
                    df[c] = pd.to_datetime(df[c], errors="raise").dt.date if len(df) else df[c]
        iss, bonds, trades = self.issuers, self.bonds, self.trades
        if iss["issuer_id"].duplicated().any():
            raise DataValidationError("issuers: duplicate issuer_id")
        bad = set(iss["sector"]) - set(SECTORS)
        if bad:
            raise DataValidationError(f"issuers: unknown sector(s) {sorted(bad)}; allowed {SECTORS}")
        for frame, label in ((iss, "issuers"), (self.rating_actions, "rating_actions")):
            bad = set(frame["rating"]) - set(NOTCH)
            if bad:
                raise DataValidationError(f"{label}: unknown rating(s) {sorted(bad)}")
        if bonds["bond_id"].duplicated().any():
            raise DataValidationError("bonds: duplicate bond_id")
        unknown_iss = set(bonds["issuer_id"]) - set(iss["issuer_id"])
        if unknown_iss:
            raise DataValidationError(f"bonds: unknown issuer_id(s) {sorted(unknown_iss)[:5]}")
        if not set(bonds["seniority"]) <= set(SENIORITIES):
            raise DataValidationError(f"bonds: seniority must be one of {SENIORITIES}")
        if not set(bonds["freq"].astype(int)) <= set(ALLOWED_FREQUENCIES):
            raise DataValidationError(f"bonds: freq must be in {ALLOWED_FREQUENCIES}")
        valid_dc = {d.value for d in DayCount}
        for frame, label in ((bonds, "bonds"), (self.gsec_bonds, "gsec_bonds")):
            if not set(frame["day_count"]) <= valid_dc:
                raise DataValidationError(f"{label}: day_count must be in {sorted(valid_dc)}")
        if (bonds["issue_size_cr"] <= 0).any() or not np.isfinite(bonds["issue_size_cr"]).all():
            raise DataValidationError("bonds: issue_size_cr must be positive and finite")
        unknown_bonds = set(trades["bond_id"]) - set(bonds["bond_id"])
        if unknown_bonds:
            raise DataValidationError(f"trades: unknown bond_id(s) {sorted(unknown_bonds)[:5]}")
        if trades["trade_id"].duplicated().any():
            raise DataValidationError("trades: duplicate trade_id")
        if not np.isfinite(trades["clean_price"].astype(float)).all():
            raise DataValidationError("trades: clean_price must be finite")
        if (trades["size_cr"] <= 0).any():
            raise DataValidationError("trades: size_cr must be positive")
        if len(self.gsec_bonds) < 6:
            raise DataValidationError("gsec_bonds: need >= 6 benchmarks to fit an NSS curve")
        qdays = set(self.gsec_quotes["date"])
        orphan = set(trades["date"]) - qdays
        if orphan:
            raise DataValidationError(
                f"trades on {len(orphan)} day(s) without G-sec quotes, e.g. {sorted(orphan)[:3]}"
            )

    # ------------------------------------------------------------------ objects
    def corporate_bonds(self) -> dict[str, Bond]:
        out = {}
        for r in self.bonds.itertuples(index=False):
            out[r.bond_id] = Bond(
                bond_id=r.bond_id, issue_date=_to_date(r.issue_date), maturity_date=_to_date(r.maturity_date),
                coupon=float(r.coupon), freq=int(r.freq), day_count=DayCount(r.day_count),
                amortization=parse_amortization(r.amortization), calendar=self.calendar,
            )
        return out

    def benchmark_bonds(self) -> dict[str, Bond]:
        out = {}
        for r in self.gsec_bonds.itertuples(index=False):
            out[r.bond_id] = Bond(
                bond_id=r.bond_id, issue_date=_to_date(r.issue_date), maturity_date=_to_date(r.maturity_date),
                coupon=float(r.coupon), freq=int(r.freq), day_count=DayCount(r.day_count),
                calendar=self.calendar,
            )
        return out

    def settle(self, dates) -> np.ndarray:
        return self.calendar.add_business_days(np.asarray(dates, dtype="datetime64[D]"), self.settlement_lag)

    # ------------------------------------------------------------------ I/O
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for name in _REQUIRED:
            getattr(self, name).to_csv(path / f"{name}.csv", index=False)
        meta = {
            "holidays": [d.isoformat() for d in self.holidays],
            "settlement_lag": self.settlement_lag,
            "source": self.source,
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "MarketData":
        path = Path(path)
        if not path.is_dir():
            raise DataValidationError(f"data directory not found: {path}")
        meta = json.loads((path / "meta.json").read_text()) if (path / "meta.json").exists() else {}
        frames = {}
        for name in _REQUIRED:
            f = path / f"{name}.csv"
            if not f.exists():
                if name == "rating_actions":
                    frames[name] = pd.DataFrame(columns=_REQUIRED[name])
                    continue
                raise DataValidationError(f"missing required file {f.name}")
            frames[name] = pd.read_csv(f, keep_default_na=False, na_values={"clean_price": [""]})
        frames["bonds"]["amortization"] = frames["bonds"]["amortization"].astype(str)
        return cls(
            **frames,
            holidays=[dt.date.fromisoformat(d) for d in meta.get("holidays", [])],
            settlement_lag=int(meta.get("settlement_lag", 1)),
            source=str(meta.get("source", "user")),
        )
