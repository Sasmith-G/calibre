"""HTTP-level integration tests (FastAPI TestClient, real engine on a small market)."""

import threading

import pytest
from fastapi.testclient import TestClient

from calibre.service.api import create_app
from calibre.service.engine import ValuationService


@pytest.fixture(scope="module")
def client(small_sim, fast_cfg):
    app = create_app(lambda: ValuationService(small_sim.data, fast_cfg), background=False)
    with TestClient(app) as c:
        yield c


def test_health_and_model(client):
    h = client.get("/api/v1/health").json()
    assert h["status"] == "ok"
    m = client.get("/api/v1/model").json()
    assert m["model_version"] and m["n_calib"] > 0 and m["levels"] == [0.5, 0.8, 0.9, 0.95, 0.99]


def test_bond_valuation_is_internally_consistent(client):
    bonds = client.get("/api/v1/bonds").json()["bonds"]
    assert len(bonds) > 10
    for b in bonds[:15]:
        v = client.get(f"/api/v1/bonds/{b['bond_id']}/valuation").json()
        p = v["point"]
        assert abs(p["dirty_price"] - p["clean_price"] - p["accrued"]) < 1e-9
        prev = None
        for iv in v["intervals"]:
            lo, hi = iv["spread_bp"]
            assert lo <= p["spread_bp"] <= hi
            plo, phi = iv["clean_price"]
            assert plo <= p["clean_price"] <= phi  # monotone map: price interval brackets price
            ylo, yhi = iv["ytm_pct"]
            assert ylo <= p["ytm_pct"] <= yhi
            if prev is not None:  # nested
                assert lo <= prev[0] and hi >= prev[1]
            prev = (lo, hi)
        assert v["cashflows"] and all(cf["amount"] > 0 for cf in v["cashflows"])
        assert p["dv01"] > 0 and p["cs01"] > 0


def test_batch_valuation(client):
    ids = [b["bond_id"] for b in client.get("/api/v1/bonds").json()["bonds"][:40]]
    r = client.post("/api/v1/valuations", json={"bond_ids": ids})
    assert r.status_code == 200 and r.json()["n"] == 40
    assert len({v["state_seq"] for v in r.json()["valuations"]}) == 1  # one consistent state


@pytest.mark.parametrize(
    "method, url, body, status",
    [
        ("get", "/api/v1/bonds/NOPE/valuation", None, 404),
        ("post", "/api/v1/valuations", {"bond_ids": []}, 422),
        ("post", "/api/v1/valuations", {"bond_ids": ["x"] * 2001}, 422),
        ("post", "/api/v1/valuations", {"bond_ids": ["NOPE"]}, 404),
        ("post", "/api/v1/valuations", {"bond_ids": ["a"], "hack": 1}, 422),
        ("post", "/api/v1/trades", {"trades": [{"bond_id": "NOPE", "clean_price": 100}]}, 404),
        ("post", "/api/v1/trades", {"trades": [{"bond_id": "x", "clean_price": -1}]}, 422),
        ("post", "/api/v1/valuations/term-sheet",
         {"issue_date": "2025-01-01", "maturity_date": "2024-01-01", "coupon": 0.08, "freq": 1,
          "issue_size_cr": 100, "sector": "NBFC", "rating": "A"}, 422),
        ("post", "/api/v1/valuations/term-sheet",
         {"issue_date": "2025-01-01", "maturity_date": "2030-01-01", "coupon": 0.08, "freq": 1,
          "issue_size_cr": 100}, 422),
        ("post", "/api/v1/valuations/term-sheet",
         {"issue_date": "2025-01-01", "maturity_date": "2030-01-01", "coupon": 0.08, "freq": 0,
          "issue_size_cr": 100, "sector": "NBFC", "rating": "A"}, 422),
        ("post", "/api/v1/valuations/term-sheet",
         {"issue_date": "2025-01-01", "maturity_date": "2030-01-01", "coupon": 0.08, "freq": 1,
          "issue_size_cr": 100, "issuer_id": "NOPE"}, 404),
    ],
)
def test_input_validation(client, method, url, body, status):
    r = getattr(client, method)(url, json=body) if body is not None else getattr(client, method)(url)
    assert r.status_code == status, r.text


def test_term_sheet_for_unknown_issuer_is_flagged(client):
    body = {"issue_date": "2025-02-01", "maturity_date": "2031-02-01", "coupon": 0.0875, "freq": 1,
            "day_count": "ACT/ACT-ISDA", "seniority": "SECURED", "issue_size_cr": 250,
            "sector": "NBFC", "rating": "AA-",
            "amortization": [{"date": "2030-02-01", "percent": 50}, {"date": "2031-02-01", "percent": 50}]}
    r = client.post("/api/v1/valuations/term-sheet", json=body)
    assert r.status_code == 200, r.text
    v = r.json()
    assert "no trading history for bond or issuer" in v["diagnostics"]["out_of_domain"]
    assert v["diagnostics"]["liquidity_bucket"] == "illiquid"
    assert sum(cf["amount"] for cf in v["cashflows"]) > 100  # principal + coupons


def test_trade_ingestion_prequential_and_fat_finger_rejected(client):
    b = client.get("/api/v1/bonds").json()["bonds"][0]["bond_id"]
    v = client.get(f"/api/v1/bonds/{b}/valuation").json()
    seq0 = v["state_seq"]
    good = {"bond_id": b, "clean_price": v["point"]["clean_price"], "size_cr": 10}
    bad = {"bond_id": b, "clean_price": v["point"]["clean_price"] + 25.0, "size_cr": 10}
    r = client.post("/api/v1/trades", json={"trades": [good, bad]}).json()
    assert r["results"][0]["accepted"] and r["results"][0]["covered"]["0.9"]
    assert not r["results"][1]["accepted"]
    assert r["results"][0]["state_seq"] == seq0 + 1


def test_retrain_swaps_model_and_close_advances_date(client):
    m0 = client.get("/api/v1/model").json()
    r = client.post("/api/v1/model/retrain?block=true").json()
    assert r["started"]
    m1 = client.get("/api/v1/model").json()
    assert m1["retrain"]["state"] == "idle" and m1["state_seq"] > m0["state_seq"]
    c = client.post("/api/v1/market/close").json()
    assert c["as_of"] > c["closed"]


def test_monitoring_and_curve(client):
    mon = client.get("/api/v1/monitoring").json()
    assert mon["backtest_prequential"]["n"] > 0
    assert set(mon["backtest_prequential"]["methods"]) >= {"calibre", "gaussian"}
    c = client.get("/api/v1/curve").json()
    assert c["fit_rmse_bp"] < 2.0 and len(c["zero_curve"]) > 20 and len(c["benchmarks"]) >= 6
    assert all(b["ytm_pct"] is not None and b["maturity_years"] > 0 for b in c["benchmarks"])


def test_ui_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()


def test_warming_returns_503_with_retry_after():
    gate = threading.Event()

    def slow():
        gate.wait(10)
        raise RuntimeError("never mind")

    app = create_app(slow, background=True)
    with TestClient(app) as c:
        r = c.get("/api/v1/model")
        assert r.status_code == 503 and r.headers.get("retry-after") == "5"
        assert c.get("/api/v1/health").json()["status"] == "warming"
        gate.set()
