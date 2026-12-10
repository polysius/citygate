import numpy as np
import pandas as pd
import pytest

from citygate.recsys.table import (
    Split,
    assert_no_time_leakage,
    factorize_events,
    time_split,
)


def synthetic_table() -> pd.DataFrame:
    """10 users x 10 items; interaction n happens at time n."""
    n = np.arange(100)
    return pd.DataFrame({"user": n % 10, "item": (n * 7 + n // 10) % 10, "rating": 3.0 + n % 3, "timestamp": n})


def test_split_is_chronological():
    assert_no_time_leakage(time_split(synthetic_table(), 0.1, 0.1))


def test_eval_rows_only_use_known_users_and_items():
    split = time_split(synthetic_table(), 0.1, 0.1)
    for part in (split.val, split.test):
        assert part["user"].isin(split.train["user"]).all()
        assert part["item"].isin(split.train["item"]).all()


def test_leakage_check_rejects_an_empty_split():
    split = time_split(synthetic_table(), 0.1, 0.1)
    empty = Split(**{**split.__dict__, "test": split.test.iloc[0:0]})
    with pytest.raises(ValueError, match="empty"):
        assert_no_time_leakage(empty)


def test_leakage_check_catches_a_shuffled_split():
    split = time_split(synthetic_table(), 0.1, 0.1)
    leaky = Split(**{**split.__dict__, "train": split.test, "test": split.train})
    with pytest.raises(ValueError, match="older"):
        assert_no_time_leakage(leaky)


def test_split_of_the_generated_log_has_no_leakage_and_80_10_10_shape(world):
    customers, offers, events = world
    table = factorize_events(events, customers["customer_id"], offers["offer_id"]).table
    split = time_split(table, 0.1, 0.1)
    assert_no_time_leakage(split)
    assert 0.75 < len(split.train) / len(table) < 0.85
    assert split.train["timestamp"].max() < split.val["timestamp"].min() <= split.val["timestamp"].max()
    assert split.val["timestamp"].max() < split.test["timestamp"].min()


def test_factorize_follows_dimension_tables_and_rejects_unknown_ids():
    events = pd.DataFrame({"customer_id": ["b", "a"], "offer_id": ["y", "x"], "event": ["click", "view"],
                           "ts": ["2025-01-02 00:00:00", "2025-01-01 00:00:00"]})
    result = factorize_events(events, pd.Series(["a", "b", "c"]), pd.Series(["x", "y"]))
    assert result.n_users == 3 and result.n_items == 2
    assert result.table["user"].tolist() == [0, 1]  # sorted by time
    assert result.table["rating"].tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="not in the dimension tables"):
        factorize_events(events, pd.Series(["a"]), pd.Series(["x", "y"]))
