"""Per-request features in plain Python, the same rules as
`crates/core/src/features.rs`: windows are [t - w, t), the card mean and the
gap use all history, maths in float64, output cast to float32.

Pandas is not used here: per request it would cost milliseconds and make the
comparison unfair to Python.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta

import numpy as np

CATEGORIES = (
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
    "shopping_net", "shopping_pos", "travel",
)
N_FEATURES = 27
FIRST_CATEGORY_INDEX = 13
NIGHT_HOURS = frozenset({22, 23, 0, 1, 2, 3})
NO_HISTORY_SECONDS = 30 * 24 * 3600


class FeatureError(ValueError):
    pass


def _as_datetime(v) -> datetime:
    return v if isinstance(v, datetime) else datetime.fromisoformat(v)


def _as_date(v) -> date:
    return v if isinstance(v, date) else date.fromisoformat(v)


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def compute(txn: dict, card: dict, history: list[dict]) -> np.ndarray:
    t = _as_datetime(txn["occurred_at"])
    past = [(_as_datetime(p["occurred_at"]), int(p["amount_cents"])) for p in history]
    if any(pt > t for pt, _ in past):
        raise FeatureError("history_after_transaction")
    birth = datetime.combine(_as_date(card["holder_birth_date"]), datetime.min.time())
    if birth > t:
        raise FeatureError("birth_date_after_transaction")

    amt = int(txn["amount_cents"]) / 100.0
    start_1h, start_24h = t - timedelta(hours=1), t - timedelta(hours=24)
    n1 = s1 = n24 = s24 = 0
    total = 0
    gap = NO_HISTORY_SECONDS
    for pt, cents in past:
        total += cents
        if start_24h <= pt < t:
            n24 += 1
            s24 += cents
            if pt >= start_1h:
                n1 += 1
                s1 += cents
        gap = min(gap, int((t - pt).total_seconds()))
    gap = max(0, min(gap, NO_HISTORY_SECONDS))
    mean_ratio = amt / ((total / 100.0) / len(past)) if past else 1.0

    out = np.zeros(N_FEATURES, dtype=np.float32)
    out[:FIRST_CATEGORY_INDEX] = [
        math.log1p(amt),
        t.hour,
        1.0 if t.hour in NIGHT_HOURS else 0.0,
        t.weekday(),
        (t - birth).days / 365.25,
        math.log1p(card["city_population"]),
        _haversine_km(card["home"]["lat"], card["home"]["lon"], txn["merchant"]["lat"], txn["merchant"]["lon"]),
        n1, s1 / 100.0, n24, s24 / 100.0,
        mean_ratio,
        math.log1p(gap),
    ]
    out[FIRST_CATEGORY_INDEX + CATEGORIES.index(txn["category"])] = 1.0
    return out
