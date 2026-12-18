import numpy as np

from verdict_train.thresholds import Costs, choose_thresholds, decide, total_cost_cents

COSTS = Costs(chargeback_fee_cents=1500, review_cents=300, false_decline_fixed_cents=500,
              false_decline_margin_bp=300)


def test_decide_bands():
    p = np.array([0.01, 0.2, 0.5, 0.9])
    assert decide(p, 0.2, 0.5).tolist() == ["APPROVE", "REVIEW", "DECLINE", "DECLINE"]


def test_cost_of_each_outcome_in_integer_cents():
    y = np.array([1, 0, 1, 0])
    amt = np.array([10_000, 10_000, 10_000, 10_000])
    verdict = np.array(["APPROVE", "APPROVE", "REVIEW", "DECLINE"])
    cost = total_cost_cents(y, amt, verdict, COSTS)
    # missed fraud: amount + fee; good approve: 0; review: flat; false decline: fixed + 3% of amount
    assert cost == (10_000 + 1500) + 0 + 300 + (500 + 300)
    assert isinstance(cost, int)


def test_chosen_thresholds_are_ordered_and_respect_review_cap():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.01).astype(int)
    p = np.clip(y * 0.7 + rng.normal(0.1, 0.15, len(y)), 0, 1)
    amt = rng.integers(500, 50_000, len(y))
    t = choose_thresholds(y, p, amt, COSTS, max_review_rate=0.02)
    assert t["review_at"] <= t["decline_at"]
    assert (decide(p, t["review_at"], t["decline_at"]) == "REVIEW").mean() <= 0.02


def test_chosen_thresholds_beat_approving_everything():
    rng = np.random.default_rng(1)
    y = (rng.random(20_000) < 0.01).astype(int)
    p = np.clip(y * 0.7 + rng.normal(0.1, 0.15, len(y)), 0, 1)
    amt = rng.integers(500, 50_000, len(y))
    t = choose_thresholds(y, p, amt, COSTS, max_review_rate=0.02)
    approve_all = total_cost_cents(y, amt, np.full(len(y), "APPROVE"), COSTS)
    assert t["cost_cents"] < approve_all
