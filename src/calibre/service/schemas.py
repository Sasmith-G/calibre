"""Request schemas (strict validation at the boundary; responses are documented in docs/API.md)."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..market.reference import RATINGS, SECTORS, SENIORITIES
from ..pricing.daycount import DayCount

MAX_BATCH = 2000


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AmortizationStep(_Strict):
    date: dt.date
    percent: float = Field(gt=0, le=100)


class TermSheetIn(_Strict):
    issue_date: dt.date
    maturity_date: dt.date
    coupon: float = Field(ge=0, lt=0.5, description="annual coupon as a decimal, e.g. 0.0825")
    freq: Literal[0, 1, 2, 4, 12]
    day_count: Literal[tuple(d.value for d in DayCount)] = DayCount.ACT_ACT_ISDA.value  # type: ignore[valid-type]
    seniority: Literal[SENIORITIES] = "UNSECURED"  # type: ignore[valid-type]
    issue_size_cr: float = Field(gt=0, le=1e6)
    issuer_id: str | None = None
    sector: Literal[SECTORS] | None = None  # type: ignore[valid-type]
    rating: Literal[RATINGS] | None = None  # type: ignore[valid-type]
    amortization: list[AmortizationStep] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def _check(self) -> "TermSheetIn":
        if self.maturity_date <= self.issue_date:
            raise ValueError("maturity_date must be after issue_date")
        if (self.maturity_date - self.issue_date).days > 365 * 60:
            raise ValueError("tenor above 60 years is not supported")
        if self.issuer_id is None and (self.sector is None or self.rating is None):
            raise ValueError("provide issuer_id, or both sector and rating")
        if self.freq == 0 and self.coupon != 0:
            raise ValueError("zero-coupon bonds (freq=0) must have coupon 0")
        return self


class ValuationRequest(_Strict):
    bond_ids: list[str] = Field(min_length=1, max_length=MAX_BATCH)
    cashflows: bool = False


class TradeIn(_Strict):
    bond_id: str
    clean_price: float = Field(gt=0, lt=1000)
    size_cr: float = Field(default=5.0, gt=0, le=1e5)


class TradesIn(_Strict):
    trades: list[TradeIn] = Field(min_length=1, max_length=MAX_BATCH)
