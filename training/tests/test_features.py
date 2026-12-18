import pandas as pd
import pytest

from verdict_train.features import (
    FEATURES,
    IDENTITY_COLUMNS,
    build_features,
    time_split,
    to_cents,
)


def _txns(rows):
    """rows: (card, iso time, amount, category)."""
    df = pd.DataFrame(rows, columns=["cc_num", "trans_date_trans_time", "amt", "category"])
    df["lat"], df["long"] = 40.0, -74.0
    df["merch_lat"], df["merch_long"] = 40.0, -74.0
    df["dob"] = "1980-01-01"
    df["city_pop"] = 1000
    df["is_fraud"] = 0
    return df


def test_velocity_counts_only_strictly_earlier_transactions():
    df = _txns([
        (1, "2020-01-01 00:00:00", 10.00, "misc_net"),
        (1, "2020-01-01 00:10:00", 20.00, "misc_net"),
        (1, "2020-01-01 00:30:00", 30.00, "misc_net"),
        (1, "2020-01-01 02:00:00", 40.00, "misc_net"),
        (2, "2020-01-01 00:20:00", 99.00, "misc_net"),  # other card, must not count
    ])
    f = build_features(df).set_index("trans_date_trans_time").query("cc_num == 1")
    assert f["txn_count_1h"].tolist() == [0, 1, 2, 0]
    assert f["amt_sum_1h"].tolist() == [0.0, 10.0, 30.0, 0.0]
    assert f["txn_count_24h"].tolist() == [0, 1, 2, 3]
    assert f["amt_sum_24h"].tolist() == [0.0, 10.0, 30.0, 60.0]


def test_future_rows_do_not_change_past_features():
    base = [
        (1, "2020-01-01 00:00:00", 10.00, "misc_net"),
        (1, "2020-01-01 00:10:00", 20.00, "misc_net"),
    ]
    before = build_features(_txns(base))
    after = build_features(_txns(base + [(1, "2020-01-01 00:20:00", 5000.00, "misc_net")]))
    pd.testing.assert_frame_equal(
        before[FEATURES].reset_index(drop=True),
        after[FEATURES].iloc[:2].reset_index(drop=True),
    )


def test_amount_ratio_is_one_without_history_and_uses_past_mean():
    df = _txns([
        (1, "2020-01-01 00:00:00", 10.00, "misc_net"),
        (1, "2020-01-02 00:00:00", 30.00, "misc_net"),
        (1, "2020-01-03 00:00:00", 40.00, "misc_net"),
    ])
    f = build_features(df)
    assert f["amt_to_card_mean"].tolist() == pytest.approx([1.0, 3.0, 2.0])


def test_identity_and_raw_merchant_columns_are_not_features():
    assert not set(FEATURES) & IDENTITY_COLUMNS
    assert "merchant" in IDENTITY_COLUMNS


def test_time_split_is_strictly_ordered():
    times = pd.date_range("2019-01-01", periods=100, freq="7D")
    df = pd.DataFrame({"ts": times, "x": range(100)})
    train, val, test = time_split(df, val_start="2020-03-21", test_start="2020-06-21")
    assert train.ts.max() < val.ts.min()
    assert val.ts.max() < test.ts.min()
    assert len(train) + len(val) + len(test) == len(df)


@pytest.mark.parametrize("amount, cents", [(12.34, 1234), (0.1, 10), (1376.0, 137600), (28948.9, 2894890)])
def test_amounts_convert_to_exact_integer_cents(amount, cents):
    assert to_cents(pd.Series([amount])).tolist() == [cents]
