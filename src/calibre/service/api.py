"""FastAPI application.

Endpoints are synchronous functions: FastAPI runs them on a worker thread pool,
so valuations genuinely execute concurrently with trade ingestion and model
swaps - which is exactly what the snapshot-consistency design is for.
"""

from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
import time
import traceback
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .. import __version__
from ..inference.config import EngineConfig
from ..market.data import DataValidationError, MarketData
from .engine import ServiceError, TermSheet, ValuationService
from .schemas import TermSheetIn, TradesIn, ValuationRequest

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class EngineHolder:
    """Builds the engine in the background so the process is live immediately
    (liveness) and reports readiness once the walk-forward build finishes."""

    def __init__(self, factory: Callable[[], ValuationService]):
        self.service: ValuationService | None = None
        self.status = "warming"
        self.error: str | None = None
        self.started = time.time()
        self.ready_at: float | None = None
        self._factory = factory

    def start(self, background: bool = True) -> None:
        def build():
            try:
                self.service = self._factory()
                self.status = "ok"
                self.ready_at = time.time()
            except Exception as e:  # pragma: no cover - surfaced on /health
                self.status = "failed"
                self.error = f"{e!r}\n{traceback.format_exc()}"

        if background:
            threading.Thread(target=build, name="calibre-build", daemon=True).start()
        else:
            build()

    def get(self) -> ValuationService:
        if self.service is None:
            if self.status == "failed":
                raise HTTPException(500, detail="engine build failed - see /api/v1/health")
            raise HTTPException(503, detail="engine warming up", headers={"Retry-After": "5"})
        return self.service


def default_factory() -> ValuationService:
    data_dir = os.environ.get("CALIBRE_DATA")
    if data_dir:
        data = MarketData.load(data_dir)
    else:
        from ..market.simulator import MarketConfig, simulate

        data = simulate(MarketConfig(seed=int(os.environ.get("CALIBRE_SEED", "7")),
                                     scenario=os.environ.get("CALIBRE_SCENARIO", "sector_shock"))).data
    svc = ValuationService(data, EngineConfig())  # the build itself uses every core
    pin_serving_threads(int(os.environ.get("CALIBRE_SERVING_THREADS", "1")))
    return svc


def pin_serving_threads(n: int = 1) -> None:
    """Serving scores a handful of rows per request. HistGradientBoosting predicts
    tree by tree, and each tree call opens an OpenMP parallel region: for one row
    that fan-out is pure overhead, and under concurrent requests the thread pools
    contend (measured: throughput flat at 27 rps from 4 to 16 clients). Serving
    therefore pins OpenMP to ``n`` threads; background retrains then also run
    narrow, which keeps them from stealing cores from request handling."""
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=n, user_api="openmp")


def create_app(factory: Callable[[], ValuationService] = default_factory, background: bool = True) -> FastAPI:
    holder = EngineHolder(factory)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        holder.start(background=background)
        yield

    app = FastAPI(
        lifespan=lifespan,
        title="CALIBRE - Conformal Spread Inference Engine",
        version=__version__,
        description="Calibrated fair-value inference for illiquid fixed income. "
        "Point estimates with distribution-free, finite-sample-valid prediction intervals.",
    )
    app.state.holder = holder

    @app.exception_handler(ServiceError)
    async def _svc_err(_: Request, exc: ServiceError):
        return JSONResponse(status_code=exc.status, content={"error": str(exc)})

    @app.exception_handler(DataValidationError)
    async def _data_err(_: Request, exc: DataValidationError):
        return JSONResponse(status_code=400, content={"error": str(exc)})

    api = "/api/v1"

    @app.get(f"{api}/health")
    def health():
        out = {"status": holder.status, "version": __version__,
               "uptime_s": round(time.time() - holder.started, 1)}
        if holder.ready_at:
            out["build_seconds"] = round(holder.ready_at - holder.started, 2)
        if holder.error:
            out["error"] = holder.error.splitlines()[0]
        return out

    @app.get(f"{api}/model")
    def model():
        return holder.get().model_info()

    @app.get(f"{api}/monitoring")
    def monitoring():
        return holder.get().monitoring()

    @app.get(f"{api}/curve")
    def curve():
        return holder.get().curve()

    @app.get(f"{api}/bonds")
    def bonds():
        return {"bonds": holder.get().universe_summary()}

    @app.get(f"{api}/issuers")
    def issuers():
        svc = holder.get()
        df = svc.data.issuers
        return {"issuers": [{"issuer_id": r.issuer_id, "name": r.name, "sector": r.sector}
                            for r in df.itertuples(index=False)]}

    @app.get(f"{api}/bonds/{{bond_id}}/valuation")
    def bond_valuation(bond_id: str, cashflows: bool = Query(True)):
        return holder.get().value_bonds([bond_id], cashflows=cashflows)[0]

    @app.post(f"{api}/valuations")
    def valuations(req: ValuationRequest):
        res = holder.get().value_bonds(req.bond_ids, cashflows=req.cashflows)
        return {"n": len(res), "valuations": res}

    @app.post(f"{api}/valuations/term-sheet")
    def term_sheet(req: TermSheetIn):
        ts = TermSheet(
            issue_date=req.issue_date, maturity_date=req.maturity_date, coupon=req.coupon, freq=req.freq,
            day_count=req.day_count, seniority=req.seniority, issue_size_cr=req.issue_size_cr,
            issuer_id=req.issuer_id, sector=req.sector, rating=req.rating,
            amortization=tuple((a.date, a.percent) for a in req.amortization),
        )
        return holder.get().value_term_sheet(ts)

    @app.post(f"{api}/trades")
    def trades(req: TradesIn):
        res = holder.get().ingest_trades([t.model_dump() for t in req.trades])
        return {"n": len(res), "results": res}

    @app.post(f"{api}/market/close")
    def close_day():
        return holder.get().close_day()

    @app.post(f"{api}/model/retrain")
    def retrain(block: bool = Query(False)):
        return holder.get().retrain(block=block)

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def index():
            return FileResponse(WEB_DIR / "index.html")

    return app
