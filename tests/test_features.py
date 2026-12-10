"""Phase 2 tests on small made-up transactions."""

import numpy as np
import pandas as pd
import pytest

from retention.features import FEATURE_COLUMNS, build_features, build_labels
from retention.segments import SEGMENTS, assign_segments

AS_OF = pd.Timestamp("2011-01-01")
RULES = {
    "champion_max_recency": 30, "champion_min_orders": 4, "champion_spend_quantile": 0.75,
    "active_max_recency": 60, "loyal_min_orders": 3, "developing_orders": 2,
}


def tx_line(customer: int, when: str, quantity: int = 1, price: float = 10.0,
            invoice: str | None = None, code: str = "10001",
            country: str = "United Kingdom") -> dict:
    """One clean transaction line. Negative quantity means a return on a C invoice."""
    is_return = quantity < 0
    return {
        "invoice": invoice or f"{'C' if is_return else ''}{customer}{when}",
        "stock_code": code, "quantity": quantity, "invoice_date": pd.Timestamp(when),
        "price": price, "revenue": quantity * price, "customer_id": customer,
        "country": country, "is_return": is_return, "is_bulk_line": quantity >= 500,
    }


def make_tx(lines: list[dict]) -> pd.DataFrame:
    """Build a transactions frame like data/clean/transactions.parquet."""
    tx = pd.DataFrame(lines)
    tx["customer_id"] = tx["customer_id"].astype("Int64")
    return tx.sort_values("invoice_date").reset_index(drop=True)


def base_lines() -> list[dict]:
    """Three customers with history before AS_OF."""
    return [
        tx_line(1, "2010-08-01"), tx_line(1, "2010-10-01"), tx_line(1, "2010-12-20"),
        tx_line(2, "2010-12-01", quantity=3, country="France"),
        tx_line(3, "2010-11-01", quantity=600), tx_line(3, "2010-11-11"),
    ]


def features(lines: list[dict], as_of: pd.Timestamp = AS_OF) -> pd.DataFrame:
    """Features with the project's windows."""
    return build_features(make_tx(lines), as_of, 180, 90)


def test_rows_on_or_after_as_of_change_no_feature() -> None:
    before = features(base_lines())
    later = [
        tx_line(1, "2011-01-01 00:00"),          # exactly at as_of
        tx_line(2, "2011-01-01 09:00", quantity=-3),
        tx_line(3, "2011-02-15", quantity=900),
        tx_line(4, "2011-03-01"),                # new customer after as_of
    ]
    after = features(base_lines() + later)
    pd.testing.assert_frame_equal(before, after)
    assert list(before.columns) == FEATURE_COLUMNS


def test_features_only_use_the_lookback_window() -> None:
    old = [tx_line(5, "2010-06-01"), tx_line(1, "2010-01-01", quantity=99)]
    pd.testing.assert_frame_equal(features(base_lines()), features(base_lines() + old))


def test_values_for_a_repeat_customer() -> None:
    f = features(base_lines()).loc[1]
    assert f["orders"] == 3 and f["recency_days"] == 12
    assert f["median_gap_days"] == np.median([61, 80])
    assert f["orders_recent"] == 1 and f["orders_previous"] == 2
    assert not f["is_single_order"] and f["is_uk"]


def test_one_order_customer_gets_median_repeat_gap() -> None:
    f = features(base_lines())
    repeat_gaps = [np.median([61, 80]), 10.0]           # customers 1 and 3
    assert f.loc[2, "median_gap_days"] == np.median(repeat_gaps)
    assert f.loc[2, "is_single_order"] and not f.loc[2, "is_uk"]
    assert f.loc[3, "is_bulk_buyer"] and not f.loc[1, "is_bulk_buyer"]


def test_return_is_not_an_order_and_does_not_reset_recency() -> None:
    lines = base_lines() + [tx_line(1, "2010-12-30", quantity=-1)]
    f = features(lines).loc[1]
    assert f["orders"] == 3 and f["recency_days"] == 12
    assert f["return_rate"] == pytest.approx(10 / 30)


def test_customer_with_only_returns_is_not_included() -> None:
    lines = base_lines() + [tx_line(9, "2010-12-15", quantity=-5)]
    assert 9 not in features(lines).index


def test_net_spend_is_floored_at_zero() -> None:
    lines = [tx_line(1, "2010-12-01"), tx_line(1, "2010-12-02", quantity=-5)]
    f = features(lines).loc[1]
    assert f["net_spend"] == 0 and f["spend_recent"] == 0


def test_labels_return_does_not_make_customer_retained() -> None:
    lines = base_lines() + [
        tx_line(1, "2011-01-10", quantity=-1),              # return only -> churned
        tx_line(2, "2011-02-01", quantity=2),               # purchase -> retained
        tx_line(3, "2011-04-01"),                           # day 90 -> outside window
        tx_line(2, "2011-02-02", quantity=-5),              # net spend below 0
    ]
    labels = build_labels(make_tx(lines), AS_OF, 90, pd.Index([1, 2, 3]))
    assert labels["churned"].to_dict() == {1: True, 2: False, 3: True}
    assert labels.loc[2, "spend_90d"] == 0 and labels.loc[1, "spend_90d"] == 0


def test_labels_ignore_rows_before_as_of() -> None:
    labels = build_labels(make_tx(base_lines()), AS_OF, 90)
    assert labels["churned"].all() and list(labels.index) == [1, 2, 3]


def test_every_customer_gets_exactly_one_segment() -> None:
    rng = np.random.default_rng(0)
    n = 2000
    f = pd.DataFrame({
        "recency_days": rng.uniform(0, 180, n),
        "orders": rng.integers(1, 12, n),
        "net_spend": rng.exponential(500, n),
    })
    segment = assign_segments(f, RULES)
    assert len(segment) == n and segment.isin(SEGMENTS).all()
    assert set(segment) == set(SEGMENTS)


def test_segment_rules_first_match_wins() -> None:
    f = pd.DataFrame({
        "recency_days": [10, 10, 50, 50, 59, 61, 61, 61],
        "orders":       [5, 5, 3, 2, 1, 3, 2, 1],
        "net_spend":    [9000, 1, 100, 100, 100, 9000, 100, 100],
    })
    expected = ["Champions", "Loyal", "Loyal", "Developing", "Recent one-time",
                "Slowing regulars", "Dormant", "Dormant"]
    assert assign_segments(f, RULES).tolist() == expected


def test_label_check_counts_later_purchases_and_windows() -> None:
    from retention.label_check import came_back_later, churn_by_window

    lines = base_lines() + [
        tx_line(1, "2011-02-15"),   # day 45: not churned at 90
        tx_line(2, "2011-05-01"),   # day 120: churned at 90, back in days 91-180
        tx_line(3, "2011-08-01"),   # day 212: churned at 180 too, not back
        tx_line(9, "2011-12-31"),   # keeps the data running past every window
    ]
    tx = make_tx(lines)
    panel = pd.DataFrame({"as_of": AS_OF, "customer_id": [1, 2, 3]})
    back = came_back_later(tx, panel, 90, 180)
    assert back.tolist() == [False, True, False]
    by_window = churn_by_window(tx, panel, [60, 90, 120, 180])
    assert by_window.iloc[0].tolist() == [False, False, False, False]
    assert by_window.iloc[1].tolist() == [True, True, True, False]
    assert by_window.iloc[2].tolist() == [True, True, True, True]
