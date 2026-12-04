"""Static reference data: rating scale, sectors, seniority, market holidays."""

from __future__ import annotations

import datetime as dt

RATINGS: tuple[str, ...] = ("AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-")
NOTCH: dict[str, int] = {r: i + 1 for i, r in enumerate(RATINGS)}  # AAA=1 ... BBB-=10
N_NOTCHES = len(RATINGS)

SECTORS: tuple[str, ...] = ("PSU", "BANK", "NBFC", "HFC", "INFRA", "MFG", "POWER")
SECTOR_CODE: dict[str, int] = {s: i for i, s in enumerate(SECTORS)}

SENIORITIES: tuple[str, ...] = ("SECURED", "UNSECURED", "SUBORDINATED")
SENIORITY_CODE: dict[str, int] = {s: i for i, s in enumerate(SENIORITIES)}


def rating_band(notch: int) -> str:
    """Coarse band used for Mondrian calibration groups and reporting."""
    if notch <= 2:
        return "AAA/AA+"
    if notch <= 4:
        return "AA/AA-"
    if notch <= 7:
        return "A"
    return "BBB"


RATING_BANDS: tuple[str, ...] = ("AAA/AA+", "AA/AA-", "A", "BBB")


def indian_market_holidays(start_year: int, end_year: int) -> list[dt.date]:
    """Fixed-date national holidays (Republic Day, Independence Day, Gandhi
    Jayanti, Christmas). Moving festival holidays are deliberately omitted:
    the calendar is configurable and real deployments load the exchange list."""
    out = []
    for y in range(start_year, end_year + 1):
        out += [dt.date(y, 1, 26), dt.date(y, 8, 15), dt.date(y, 10, 2), dt.date(y, 12, 25)]
    return out
