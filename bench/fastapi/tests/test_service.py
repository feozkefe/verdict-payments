"""The FastAPI benchmark service must do the same work as the Rust service,
or the speed comparison means nothing. These tests pin that down."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from bench_service.app import create_app
from bench_service.features import compute

ROOT = Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "crates/core/tests/fixtures/features.json"
SCENARIOS = ROOT / "web/scenarios.json"


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(ROOT / "models", "lgbm-001", ROOT / "models/thresholds-001.json"))


def fixture_rows():
    data = json.loads(FIXTURE.read_text())
    for card in data["cards"]:
        profile = {
            "holder_birth_date": card["holder_birth_date"],
            "home": {"lat": card["home_lat"], "lon": card["home_lon"]},
            "city_population": card["city_population"],
        }
        seen = []
        for t in card["transactions"]:
            if "features" in t:
                txn = {
                    "occurred_at": t["occurred_at"],
                    "amount_cents": t["amount_cents"],
                    "category": t["category"],
                    "merchant": {"lat": t["merchant_lat"], "lon": t["merchant_lon"]},
                }
                yield txn, profile, list(seen), t["features"]
            seen.append({"occurred_at": t["occurred_at"], "amount_cents": t["amount_cents"]})


def test_features_match_the_rust_parity_fixture():
    rows = list(fixture_rows())
    assert len(rows) >= 900
    for txn, card, history, expected in rows:
        got = compute(txn, card, history)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, np.asarray(expected, np.float32), rtol=1e-6, atol=1e-6)


def test_every_demo_scenario_gets_its_expected_verdict_and_score(client):
    for s in json.loads(SCENARIOS.read_text())["scenarios"]:
        r = client.post("/v1/decisions", json=s["request"], headers={"Idempotency-Key": s["id"]})
        assert r.status_code == 200, (s["id"], r.text)
        body = r.json()
        assert body["verdict"] == s["expect"], s["id"]
        if s["rule"] is None:
            assert body["score"] == pytest.approx(s["python_score"], abs=1e-6), s["id"]
        assert len(body["reasons"]) <= 3


def test_blocked_card_is_declined_with_its_reason_first(client):
    s = next(s for s in json.loads(SCENARIOS.read_text())["scenarios"] if s["rule"] == "blocked_card")
    body = client.post("/v1/decisions", json=s["request"], headers={"Idempotency-Key": "k"}).json()
    assert body["verdict"] == "DECLINE"
    assert body["reasons"][0] == "BLOCKED_CARD"


def test_idempotency_key_is_required(client):
    s = json.loads(SCENARIOS.read_text())["scenarios"][0]
    r = client.post("/v1/decisions", json=s["request"])
    assert r.status_code == 400
    assert r.json()["error"] == "missing_idempotency_key"


def test_unknown_fields_are_rejected(client):
    s = json.loads(SCENARIOS.read_text())["scenarios"][0]
    r = client.post("/v1/decisions", json={**s["request"], "extra": 1}, headers={"Idempotency-Key": "k"})
    assert r.status_code == 422


RUST_DECISIONS = Path(__file__).parent / "fixtures/rust_decisions.json"


def test_responses_match_the_rust_service(client):
    """Verdict, score and reason codes the Rust service returned for every
    demo scenario (recorded by bench/load/record_rust.py)."""
    recorded = json.loads(RUST_DECISIONS.read_text())
    scenarios = {s["id"]: s for s in json.loads(SCENARIOS.read_text())["scenarios"]}
    assert set(recorded) == set(scenarios)
    for sid, want in recorded.items():
        body = client.post("/v1/decisions", json=scenarios[sid]["request"], headers={"Idempotency-Key": sid}).json()
        assert body["verdict"] == want["verdict"], sid
        assert body["reasons"] == want["reasons"], sid
        assert body["score"] == pytest.approx(want["score"], abs=1e-6), sid
