import numpy as np
import pandas as pd

from verdict_train.features import CATEGORIES, FEATURES, NUMERIC_FEATURES, build_features
from verdict_train.serving import typical_values


def _raw():
    ts = pd.date_range("2020-01-01", periods=40, freq="7h")
    return pd.DataFrame({
        "cc_num": [1] * 20 + [2] * 20, "trans_date_trans_time": ts.astype(str),
        "amt": np.linspace(1, 400, 40).round(2), "category": (CATEGORIES * 3)[:40],
        "dob": "1980-05-05", "city_pop": 1000, "lat": 40.0, "long": -75.0,
        "merch_lat": 40.5, "merch_long": -75.5, "is_fraud": 0,
    })


def test_typical_values_cover_every_feature_in_order():
    df = build_features(_raw())
    t = typical_values(df)
    assert list(t["features"]) == FEATURES
    assert len(t["values"]) == len(FEATURES)


def test_typical_category_is_one_hot_of_most_common():
    df = build_features(_raw())
    t = typical_values(df)
    cats = dict(zip(FEATURES, t["values"]))
    assert sum(cats[f"cat_{c}"] for c in CATEGORIES) == 1.0
    top = df["category"].value_counts().idxmax()
    assert cats[f"cat_{top}"] == 1.0


def test_typical_numeric_values_are_medians():
    df = build_features(_raw())
    t = dict(zip(FEATURES, typical_values(df)["values"]))
    for f in NUMERIC_FEATURES:
        assert t[f] == float(np.float32(df[f].median()))
