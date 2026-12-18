"""Feature engineering for the payment fraud model.

Every feature uses only the transaction itself, the card's static profile
and the card's *strictly earlier* transactions, so the same values can be
computed online in the Rust service at decision time.

Identity fields (card number, names, address, job) and the raw merchant
name are never features; see `IDENTITY_COLUMNS`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
    "shopping_net", "shopping_pos", "travel",
]

IDENTITY_COLUMNS = frozenset({
    "cc_num", "first", "last", "gender", "street", "city", "state", "zip", "job",
    "dob", "trans_num", "unix_time", "merchant",
})

NIGHT_HOURS = frozenset({22, 23, 0, 1, 2, 3})
NO_HISTORY_SECONDS = 30 * 24 * 3600  # stand-in for "first transaction seen"

NUMERIC_FEATURES = [
    "log_amt", "hour", "is_night", "day_of_week", "age_years", "log_city_pop",
    "distance_km", "txn_count_1h", "amt_sum_1h", "txn_count_24h", "amt_sum_24h",
    "amt_to_card_mean", "log_seconds_since_prev",
]
FEATURES = NUMERIC_FEATURES + [f"cat_{c}" for c in CATEGORIES]


def to_cents(amount: pd.Series) -> pd.Series:
    """Dollar amounts with at most two decimals to exact integer cents."""
    return (amount * 100).round().astype("int64")


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _past_window(df: pd.DataFrame, window: str) -> tuple[pd.Series, pd.Series]:
    """Count and sum of amounts in [t - window, t) per card. df is sorted by card, ts."""
    r = df.groupby("cc_num", sort=False).rolling(window, on="ts", closed="left")["amt"]
    count = r.count().fillna(0).to_numpy()
    total = r.sum().fillna(0.0).to_numpy()
    return count, total


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return `raw` (original row order) plus `ts`, `amt_cents` and all FEATURES."""
    df = raw.copy()
    df["_row"] = np.arange(len(df))
    df["ts"] = pd.to_datetime(df["trans_date_trans_time"])
    df = df.sort_values(["cc_num", "ts", "_row"], kind="mergesort").reset_index(drop=True)

    df["amt_cents"] = to_cents(df["amt"])
    df["log_amt"] = np.log1p(df["amt"])
    df["hour"] = df["ts"].dt.hour
    df["is_night"] = df["hour"].isin(NIGHT_HOURS).astype("int8")
    df["day_of_week"] = df["ts"].dt.dayofweek
    df["age_years"] = (df["ts"] - pd.to_datetime(df["dob"])).dt.days / 365.25
    df["log_city_pop"] = np.log1p(df["city_pop"])
    df["distance_km"] = _haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

    df["txn_count_1h"], df["amt_sum_1h"] = _past_window(df, "1h")
    df["txn_count_24h"], df["amt_sum_24h"] = _past_window(df, "24h")

    g = df.groupby("cc_num", sort=False)
    prev_n = g.cumcount()
    prev_sum = g["amt"].cumsum() - df["amt"]
    prev_mean = prev_sum / prev_n.where(prev_n > 0)
    df["amt_to_card_mean"] = (df["amt"] / prev_mean).fillna(1.0)

    gap = g["ts"].diff().dt.total_seconds().fillna(NO_HISTORY_SECONDS)
    df["log_seconds_since_prev"] = np.log1p(gap.clip(lower=0, upper=NO_HISTORY_SECONDS))

    for c in CATEGORIES:
        df[f"cat_{c}"] = (df["category"] == c).astype("int8")

    df = df.sort_values("_row").drop(columns="_row").reset_index(drop=True)
    df[FEATURES] = df[FEATURES].astype("float32")
    return df


def time_split(df: pd.DataFrame, val_start: str, test_start: str):
    """Split on the `ts` column: train < val_start <= val < test_start <= test."""
    v, t = pd.Timestamp(val_start), pd.Timestamp(test_start)
    return df[df.ts < v], df[(df.ts >= v) & (df.ts < t)], df[df.ts >= t]
