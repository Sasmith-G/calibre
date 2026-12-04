"""Concurrency invariants of the online service.

* Snapshot consistency: every response equals a re-computation against the
  exact published state it reports (no torn reads across model / calibration).
* No lost updates: every accepted print is in the final state.
* Monotone publication: a reader never observes state going backwards.
* Single-flight retrain, and prints ingested during a retrain are re-scored
  into the new model's calibration buffer.
"""

import threading

import numpy as np
import pytest

import calibre.service.engine as engine_mod
from calibre.service.engine import ValuationService


@pytest.fixture()
def service(small_sim, fast_cfg):
    return ValuationService(small_sim.data, fast_cfg, keep_history=True)


def _fair_price(svc, b):
    return svc.value_bonds([b])[0]["point"]["clean_price"]


def test_snapshot_consistency_under_concurrent_reads_writes_and_retrain(service):
    svc = service
    bonds = [b["bond_id"] for b in svc.universe_summary()[:30]]
    prices = {b: _fair_price(svc, b) for b in bonds}
    responses, errors, seen = [], [], {}
    stop = threading.Event()

    def reader(k):
        rng = np.random.default_rng(k)
        last = -1
        while not stop.is_set():
            ids = list(rng.choice(bonds, size=3, replace=False))
            try:
                vs = svc.value_bonds(ids)
            except Exception as e:  # pragma: no cover
                errors.append(repr(e))
                return
            seqs = {v["state_seq"] for v in vs}
            assert len(seqs) == 1
            s = seqs.pop()
            if s < last:
                errors.append(f"reader {k} saw seq go backwards {last}->{s}")
            last = s
            responses.append((ids, vs))

    accepted_total = [0]

    def writer(k):
        rng = np.random.default_rng(100 + k)
        for _ in range(25):
            b = str(rng.choice(bonds))
            try:
                r = svc.ingest_trades([{"bond_id": b, "clean_price": prices[b] + rng.normal(0, 0.05), "size_cr": 5}])
            except Exception as e:  # pragma: no cover
                errors.append(repr(e))
                return
            accepted_total[0] += sum(x["accepted"] for x in r)

    readers = [threading.Thread(target=reader, args=(k,)) for k in range(6)]
    writers = [threading.Thread(target=writer, args=(k,)) for k in range(3)]
    for t in readers + writers:
        t.start()
    svc.retrain(block=True)
    for t in writers:
        t.join()
    stop.set()
    for t in readers:
        t.join()
    assert not errors, errors[:3]
    assert len(responses) > 50
    # re-derive a sample of responses from the recorded state they claim, bypassing
    # the per-state memo: proves the cache never served another state's predictions
    for ids, vs in responses[:: max(1, len(responses) // 60)]:
        again = svc._value_with_state(svc.history[vs[0]["state_seq"]], ids, use_cache=False)
        for a, b in zip(vs, again):
            assert a["point"] == b["point"] and a["intervals"] == b["intervals"]
            assert a["model_version"] == b["model_version"]
    # no lost updates
    assert len(svc.state.live_rows) == accepted_total[0]
    assert svc.state.seq == max(svc.history)



def test_valuation_is_bitwise_batch_invariant(service):
    """A bond's valuation must not depend on what it is batched with (BLAS gemv
    blocking once made the last ULP differ between batch sizes)."""
    svc = service
    ids = [b["bond_id"] for b in svc.universe_summary()]
    st = svc.state
    alone = [svc._value_with_state(st, [b], use_cache=False)[0] for b in ids[:25]]
    together = svc._value_with_state(st, ids, use_cache=False)[:25]
    for a, b in zip(alone, together):
        assert a["point"] == b["point"] and a["intervals"] == b["intervals"]


def test_state_cache_is_per_state_and_matches_fresh_computation(service):
    svc = service
    ids = [b["bond_id"] for b in svc.universe_summary()[:12]]
    st0 = svc.state
    cached = svc.value_bonds(ids)
    assert "universe" in st0.cache
    assert cached == svc._value_with_state(st0, ids, use_cache=False)
    b = ids[0]
    svc.ingest_trades([{"bond_id": b, "clean_price": cached[0]["point"]["clean_price"] - 0.02, "size_cr": 20}])
    st1 = svc.state
    assert st1.seq == st0.seq + 1 and st1.cache == {} and st1.cache is not st0.cache  # fresh memo
    after = svc.value_bonds([b])[0]
    assert after["state_seq"] == st1.seq
    assert after == svc._value_with_state(st1, [b], use_cache=False)[0]
    assert after["diagnostics"]["days_since_last_print"] == 0  # the new print is reflected


def test_retrain_is_single_flight_and_rescores_late_prints(service, monkeypatch):
    svc = service
    gate, entered = threading.Event(), threading.Event()
    real = engine_mod.train_snapshot

    def slow_train(*a, **kw):
        entered.set()
        gate.wait(30)
        return real(*a, **kw)

    monkeypatch.setattr(engine_mod, "train_snapshot", slow_train)
    first = svc.retrain()
    assert first["started"]
    entered.wait(10)
    second = svc.retrain()
    assert second["started"] is False and second["state"] == "running"
    b = svc.universe_summary()[0]["bond_id"]
    p = _fair_price(svc, b)
    late = svc.ingest_trades([{"bond_id": b, "clean_price": p, "size_cr": 5} for _ in range(4)])
    n_late = sum(r["accepted"] for r in late)
    gate.set()
    for _ in range(600):
        if svc.retrain_status["state"] != "running":
            break
        threading.Event().wait(0.05)
    st = svc.retrain_status
    assert st["state"] == "idle", st
    assert st["rescored_late_prints"] == n_late
    assert svc.state.snapshot.version == st["last_version"]
