"""The 20 demo scenarios and the threshold trade-off curve for the demo page.

Scenarios are synthetic: no real person or card. Each one is a complete
/v1/decisions request. Its expected score band (APPROVE / REVIEW / DECLINE
under the current policy thresholds) is checked here with Python features
and again in Rust (crates/api/tests/demo.rs), so a new model or policy that
moves a scenario out of its band fails the build instead of quietly making
the demo tell a different story.

Usage: python -m verdict_train.scenarios RAW_DIR CACHE_PARQUET REPO_ROOT
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from verdict_train.data import TEST_START, VAL_START, load_features
from verdict_train.features import FEATURES, build_features, time_split

MODEL_VERSION = "lgbm-001"
POLICY_VERSION = "thresholds-001"

HOME = {"lat": 39.95, "lon": -75.16}   # a mid-size US city, as in the simulator
NEAR = {"lat": 39.97, "lon": -75.12}   # a few km from home
FAR = {"lat": 34.05, "lon": -118.24}   # the other coast
CARD = {"blocked": False, "holder_birth_date": "1986-04-11", "home": HOME, "city_population": 150_000}


def routine(days: int, every_h: float, amount: float, jitter: float = 0.25, seed: int = 1):
    """A steady past: one payment every `every_h` hours for `days` days."""
    rng = np.random.default_rng(seed)
    out, h = [], every_h
    while h < days * 24:
        out.append((h + rng.uniform(-2, 2), round(amount * (1 + rng.uniform(-jitter, jitter)), 2)))
        h += every_h
    return out


def burst(*items):
    """Recent payments, given as (minutes_before, amount)."""
    return [(m / 60.0, a) for m, a in items]


S = dict  # brevity below

SCENARIOS = [
    # --- approved ---------------------------------------------------------
    S(id="weekly-groceries", title="Weekly groceries", expect="APPROVE",
      story="Saturday afternoon at the usual supermarket, a typical amount for this card.",
      at="2020-07-11 15:20:00", amount=68.40, category="grocery_pos", merchant=NEAR,
      history=routine(60, 30, 55.0)),
    S(id="gas-morning", title="Filling up before work", expect="APPROVE",
      story="Tuesday morning at a petrol station near home.",
      at="2020-07-14 07:45:00", amount=42.10, category="gas_transport", merchant=NEAR,
      history=routine(60, 30, 45.0, seed=2)),
    S(id="dinner-out", title="Dinner out", expect="APPROVE",
      story="Friday evening, a restaurant in town.",
      at="2020-07-17 20:10:00", amount=58.00, category="food_dining", merchant=NEAR,
      history=routine(60, 30, 50.0, seed=3)),
    S(id="pharmacy", title="Pharmacy", expect="APPROVE",
      story="Midday purchase at a health store.",
      at="2020-07-15 12:30:00", amount=23.75, category="health_fitness", merchant=NEAR,
      history=routine(60, 30, 40.0, seed=4)),
    S(id="hardware-store", title="Hardware store", expect="APPROVE",
      story="Home improvement on a Sunday, in line with past spending.",
      at="2020-07-12 11:05:00", amount=74.90, category="home", merchant=NEAR,
      history=routine(60, 30, 60.0, seed=5)),
    S(id="toy-shop", title="Toy shop", expect="APPROVE",
      story="A birthday present on a weekend afternoon.",
      at="2020-07-18 16:40:00", amount=36.99, category="kids_pets", merchant=NEAR,
      history=routine(60, 30, 45.0, seed=6)),
    S(id="haircut", title="Haircut", expect="APPROVE",
      story="Personal care, lunchtime, nearby.",
      at="2020-07-16 13:15:00", amount=32.00, category="personal_care", merchant=NEAR,
      history=routine(60, 30, 40.0, seed=7)),
    S(id="cinema", title="Cinema tickets", expect="APPROVE",
      story="Two tickets on a Saturday evening.",
      at="2020-07-18 19:00:00", amount=24.50, category="entertainment", merchant=NEAR,
      history=routine(60, 30, 40.0, seed=8)),
    # --- review -----------------------------------------------------------
    S(id="late-night-online", title="Late-night online order", expect="REVIEW",
      story="11 pm, an online order about twenty times this card's usual amount.",
      at="2020-07-22 23:20:00", amount=820.00, category="shopping_net", merchant=NEAR,
      history=routine(60, 30, 45.0, seed=9)),
    S(id="new-card-online", title="First payment on a new card", expect="REVIEW",
      story="No history at all, and the first payment is a large late-evening online order.",
      at="2020-07-20 23:10:00", amount=800.00, category="shopping_net", merchant=NEAR, history=[]),
    S(id="late-groceries-large", title="Huge late grocery bill", expect="REVIEW",
      story="An $800 grocery bill at 11 pm from a card that spends about $45 a visit.",
      at="2020-07-21 23:20:00", amount=800.00, category="grocery_pos", merchant=NEAR,
      history=routine(60, 30, 45.0, seed=10)),
    S(id="far-from-home", title="Tickets across the country", expect="REVIEW",
      story="Entertainment thousands of kilometres from home, late at night, far above normal.",
      at="2020-07-23 23:10:00", amount=800.00, category="entertainment", merchant=FAR,
      history=routine(60, 30, 45.0, seed=11)),
    S(id="vet-2am", title="Emergency vet at 2 am", expect="REVIEW",
      story="Could be a real emergency, could be fraud: exactly what a human should look at.",
      at="2020-07-25 02:15:00", amount=800.00, category="kids_pets", merchant=NEAR,
      history=routine(60, 30, 45.0, seed=13)),
    S(id="busy-day", title="Unusually busy day", expect="REVIEW",
      story="The fifth purchase today, late evening, and by far the biggest.",
      at="2020-07-24 23:15:00", amount=800.00, category="home", merchant=NEAR,
      history=burst((60, 70.0), (180, 85.0), (300, 60.0), (420, 90.0)) + routine(60, 30, 45.0, seed=12)),
    # --- declined ---------------------------------------------------------
    S(id="night-burst", title="Night-time spending spree", expect="DECLINE",
      story="Third large online purchase within an hour, close to midnight.",
      at="2020-07-01 23:40:00", amount=980.00, category="shopping_net", merchant=NEAR,
      history=burst((30, 910.0), (45, 870.0)) + routine(30, 72, 20.0, seed=14)),
    S(id="after-midnight-online", title="Online order after midnight", expect="DECLINE",
      story="Same card and amount as the 11 pm order, but at 00:20. The hour matters a lot to this model.",
      at="2020-07-22 00:20:00", amount=820.00, category="shopping_net", merchant=NEAR,
      history=routine(60, 30, 45.0, seed=9)),
    S(id="grocery-2am", title="Supermarket at 2 am", expect="DECLINE",
      story="A $350 grocery charge at 2 am on a card that shops in the afternoon.",
      at="2020-07-26 02:10:00", amount=350.00, category="grocery_pos", merchant=NEAR,
      history=routine(60, 30, 45.0, seed=15)),
    S(id="tickets-2am", title="Tickets at 2 am", expect="DECLINE",
      story="$850 of entertainment at 2 am, nearly twenty times the usual spend.",
      at="2020-07-27 02:05:00", amount=850.00, category="entertainment", merchant=NEAR,
      history=routine(60, 30, 45.0, seed=16)),
    S(id="card-testing", title="Small tests, then a big one", expect="DECLINE",
      story="Three tiny charges in ten minutes, then a large online order at 1:30 am.",
      at="2020-07-29 01:30:00", amount=900.00, category="shopping_net", merchant=NEAR,
      history=burst((10, 1.0), (15, 2.5), (20, 1.5)) + routine(60, 30, 45.0, seed=18)),
    S(id="blocked-card", title="Card reported stolen", expect="DECLINE", rule="blocked_card",
      story="An ordinary purchase, but the card was blocked. Hard rules run before the model.",
      at="2020-07-30 12:00:00", amount=45.00, category="grocery_pos", merchant=NEAR,
      history=routine(60, 30, 50.0, seed=19), blocked=True),
]


def build_request(s: dict) -> dict:
    at = datetime.fromisoformat(s["at"])
    hist = sorted(((at - timedelta(hours=h)), a) for h, a in s["history"])
    return {
        "transaction_id": f"demo-{s['id']}",
        "amount_cents": int(round(s["amount"] * 100)),
        "category": s["category"],
        "occurred_at": at.isoformat(),
        "merchant": s["merchant"],
        "card": {**CARD, "blocked": bool(s.get("blocked", False))},
        "history": [{"occurred_at": t.replace(microsecond=0).isoformat(), "amount_cents": int(round(a * 100))}
                    for t, a in hist],
    }


def scenario_features(req: dict) -> np.ndarray:
    """Features of the scenario payment, via the training feature code."""
    rows = [(h["occurred_at"], h["amount_cents"]) for h in req["history"]]
    rows.append((req["occurred_at"], req["amount_cents"]))
    card = req["card"]
    raw = pd.DataFrame({
        "cc_num": 1, "trans_date_trans_time": [t.replace("T", " ") for t, _ in rows],
        "amt": [c / 100 for _, c in rows], "category": req["category"],
        "dob": card["holder_birth_date"], "city_pop": card["city_population"],
        "lat": card["home"]["lat"], "long": card["home"]["lon"],
        "merch_lat": req["merchant"]["lat"], "merch_long": req["merchant"]["lon"], "is_fraud": 0,
    })
    return build_features(raw)[FEATURES].to_numpy(np.float32)[-1]


def band(score: float, review_at: float, decline_at: float) -> str:
    return "DECLINE" if score >= decline_at else "REVIEW" if score >= review_at else "APPROVE"


def tradeoff_curve(y: np.ndarray, p: np.ndarray, extra: tuple[float, ...] = ()) -> list[dict]:
    """For a single cut-off t (flag if score >= t): share of fraud caught and
    good payments stopped per 10,000. Points on a log grid, plus `extra`
    thresholds (the live policy's) at their exact values."""
    y = np.asarray(y)
    good = (y == 0).sum()
    fraud = (y == 1).sum()
    out = []
    grid = np.round(np.logspace(-4, 0, 61), 6).tolist() + [float(t) for t in extra]
    for t in sorted(set(grid)):
        flag = p >= t
        out.append({"threshold": float(t),
                    "fraud_caught": float((flag & (y == 1)).sum() / fraud),
                    "good_stopped_per_10k": float((flag & (y == 0)).sum() / good * 10_000)})
    return out


def _session(root: Path):
    return ort.InferenceSession(str(root / "models" / f"{MODEL_VERSION}.onnx"), providers=["CPUExecutionProvider"])


def _score(sess, x: np.ndarray) -> np.ndarray:
    outs = sess.run(None, {"features": np.atleast_2d(x).astype(np.float32)})
    return next(o for o in outs if o.ndim == 2)[:, 1]


def main(raw_dir: Path, cache: Path, root: Path) -> None:
    policy = json.loads((root / "models" / f"{POLICY_VERSION}.json").read_text())
    sess = _session(root)
    out, bad = [], []
    for s in SCENARIOS:
        req = build_request(s)
        score = float(_score(sess, scenario_features(req))[0])
        got = band(score, policy["review_at"], policy["decline_at"])
        if "rule" not in s and got != s["expect"]:
            bad.append(f"{s['id']}: expected {s['expect']}, score {score:.4f} is {got}")
        print(f"{s['id']:24s} {score:8.4f} {got:8s} expect {s['expect']}")
        out.append({"id": s["id"], "title": s["title"], "story": s["story"], "expect": s["expect"],
                    "rule": s.get("rule"), "python_score": score, "request": req})
    if bad:
        raise SystemExit("scenarios out of band:\n" + "\n".join(bad))

    df = load_features(raw_dir, cache)
    _, _, te = time_split(df, VAL_START, TEST_START)
    curve = tradeoff_curve(te.is_fraud.to_numpy(), _score(sess, te[FEATURES].to_numpy()),
                           extra=(policy["review_at"], policy["decline_at"]))

    web = root / "web"
    web.mkdir(exist_ok=True)
    meta = {"model_version": MODEL_VERSION, "policy_version": POLICY_VERSION,
            "review_at": policy["review_at"], "decline_at": policy["decline_at"]}
    (web / "scenarios.json").write_text(json.dumps({**meta, "scenarios": out}, indent=1) + "\n")
    (web / "tradeoff.json").write_text(json.dumps(
        {**meta, "source": "test period 2020-06-21 to 2020-12-31, 555,719 payments", "points": curve},
        indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
