import numpy as np

from verdict_train.scenarios import SCENARIOS, band, build_request, scenario_features, tradeoff_curve
from verdict_train.features import FEATURES


def test_twenty_scenarios_with_unique_ids():
    assert len(SCENARIOS) == 20
    assert len({s["id"] for s in SCENARIOS}) == 20


def test_every_band_is_represented():
    expects = {s["expect"] for s in SCENARIOS}
    assert expects == {"APPROVE", "REVIEW", "DECLINE"}


def test_request_uses_integer_cents_and_iso_times():
    r = build_request(SCENARIOS[0])
    assert isinstance(r["amount_cents"], int)
    assert all(isinstance(h["amount_cents"], int) for h in r["history"])
    assert "T" in r["occurred_at"]
    assert all(h["occurred_at"] < r["occurred_at"] for h in r["history"])


def test_features_have_model_order():
    f = scenario_features(build_request(SCENARIOS[0]))
    assert f.shape == (len(FEATURES),)


def test_band_edges():
    assert band(0.0, 0.01, 0.9) == "APPROVE"
    assert band(0.01, 0.01, 0.9) == "REVIEW"
    assert band(0.9, 0.01, 0.9) == "DECLINE"


def test_tradeoff_curve_is_monotonic():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.02).astype(int)
    p = np.clip(y * 0.6 + rng.random(5000) * 0.5, 0, 1)
    curve = tradeoff_curve(y, p)
    caught = [c["fraud_caught"] for c in curve]
    stopped = [c["good_stopped_per_10k"] for c in curve]
    assert caught == sorted(caught, reverse=True)
    assert stopped == sorted(stopped, reverse=True)


def test_tradeoff_curve_contains_policy_thresholds_exactly():
    rng = np.random.default_rng(1)
    y = (rng.random(2000) < 0.05).astype(int)
    p = rng.random(2000)
    curve = tradeoff_curve(y, p, extra=(0.009261187281287938, 0.94))
    ts = [c["threshold"] for c in curve]
    assert 0.009261187281287938 in ts and 0.94 in ts
    assert ts == sorted(ts)
