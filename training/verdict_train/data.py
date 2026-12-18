"""Load the raw Sparkov CSVs and cache engineered features as parquet."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from verdict_train.features import build_features

# The Kaggle files are already split in time: the test file starts right after
# the train file ends. Validation is the last three months of the train file.
VAL_START = "2020-03-21"
TEST_START = "2020-06-21 12:14:00"


def load_features(raw_dir: Path, cache: Path | None = None) -> pd.DataFrame:
    if cache and cache.exists():
        return pd.read_parquet(cache)
    t = time.perf_counter()
    raw = pd.concat(
        [pd.read_csv(raw_dir / f, index_col=0) for f in ("fraudTrain.csv", "fraudTest.csv")],
        ignore_index=True,
    )
    df = build_features(raw)
    print(f"built features for {len(df):,} rows in {time.perf_counter() - t:.0f}s")
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
    return df
