"""API smoke tests.

`TestClient` is deliberately used WITHOUT its context manager: entering the
context fires FastAPI's startup event, which spins up the live scanner and
would reach the network. These tests only exercise routes that read static
config or in-process state.
"""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_reports_engine_liveness_not_just_web_liveness():
    r = client.get("/health")
    body = r.json()
    assert set(body) >= {"ok", "open_trades", "seconds_since_cycle", "stall_threshold_sec"}
    assert (r.status_code == 200) == body["ok"]


def test_health_returns_503_once_the_engine_stalls(monkeypatch):
    """The regression this endpoint exists for: a hung cycle thread used to
    report healthy, so the supervisor never restarted it and the desk sat dead
    through an open. A stall must be a non-200 or the supervisor cannot act.
    """
    from app import main as main_mod

    monkeypatch.setattr(main_mod.engine, "last_cycle_ts",
                        time.time() - (main_mod.STALL_SEC + 60), raising=False)
    r = client.get("/health")
    assert r.status_code == 503
    assert r.json()["ok"] is False
    assert "has not completed a cycle" in r.json()["error"]


def test_charges_endpoint_exposes_the_india_rate_card():
    r = client.get("/charges")
    assert r.status_code == 200
    body = r.json()
    assert body["tax_rate_pct"] == pytest.approx(30.0)
    assert "INR" in body["regime"]


def test_no_live_order_route_exists():
    """PAPER-ONLY is this project's hard line. If a real order path is ever
    added, this is the tripwire that fails first.
    """
    paths = {getattr(r, "path", "") for r in app.routes}
    forbidden = {"/order", "/orders", "/place_order", "/placeorder",
                 "/trade/live", "/broker/order", "/execute"}
    assert not (paths & forbidden)
    assert not [p for p in paths if "order" in p.lower()]
