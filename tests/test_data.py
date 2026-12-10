"""Tests for the cleaning steps in retention.data, on small made-up data."""
from typing import Any

import pandas as pd
import pytest
from conftest import line, make_raw

from retention.data import DataValidationError, clean_transactions


def clean(lines: list[dict[str, Any]], config: dict[str, Any]):
    """Run the full cleaning on made-up lines."""
    return clean_transactions(make_raw(lines), config)


def step(result, name: str) -> pd.Series:
    """The step-log row with this name."""
    return result.steps.set_index("step").loc[name]


# --- sheet overlap ---------------------------------------------------------
def test_sheet_overlap_removed_when_rows_are_exact_copies(config):
    shared = [line("2", "10002", 1, 2.0, "2010-12-02 10:00")]
    lines = (
        [line("1", "10001", 1, 1.0, "2010-11-30 10:00")]
        + shared
        + [{**r, "source_sheet": "S2"} for r in shared]
        + [line("3", "10003", 1, 3.0, "2010-12-10 10:00", sheet="S2")]
    )
    result = clean(lines, config)
    assert step(result, "Remove sheet overlap")["rows_removed"] == 1
    assert sorted(result.transactions["invoice"]) == ["1", "2", "3"]


def test_sheet_overlap_stops_when_rows_differ(config):
    lines = [
        line("1", "10001", 1, 1.0, "2010-12-02 10:00", sheet="S1"),
        line("1", "10001", 2, 1.0, "2010-12-02 10:00", sheet="S2"),  # different quantity
    ]
    with pytest.raises(DataValidationError, match="not exact copies"):
        clean(lines, config)


# --- missing customer IDs --------------------------------------------------
def test_missing_customer_ids_dropped_and_revenue_reported(config):
    lines = [
        line("1", "10001", 2, 5.0, "2010-01-01 10:00"),
        line("2", "10001", 3, 4.0, "2010-01-02 10:00", customer=None),
    ]
    result = clean(lines, config)
    dropped = step(result, "Drop lines with no customer ID")
    assert dropped["rows_removed"] == 1
    assert dropped["revenue_removed"] == pytest.approx(12.0)
    assert result.transactions["customer_id"].notna().all()


# --- returns ---------------------------------------------------------------
def test_return_kept_as_negative_revenue_on_its_own_date(config):
    lines = [
        line("1", "10001", 10, 2.0, "2010-01-01 10:00"),
        line("C2", "10001", -4, 2.0, "2010-02-01 10:00"),
    ]
    tx = clean(lines, config).transactions
    ret = tx[tx["is_return"]].iloc[0]
    assert ret["invoice_date"] == pd.Timestamp("2010-02-01 10:00")
    assert ret["revenue"] == pytest.approx(-8.0)
    assert tx["revenue"].sum() == pytest.approx(12.0)


def test_is_return_comes_from_quantity_and_c_invoice_with_positive_quantity_is_reported(config):
    lines = [
        line("1", "10001", 5, 2.0, "2010-01-01 10:00"),
        line("C2", "10001", 1, 2.0, "2010-01-02 10:00"),  # C prefix, positive quantity
    ]
    result = clean(lines, config)
    tx = result.transactions
    assert not tx["is_return"].any()
    assert result.summary["sign_checks_raw"]["c_invoice_positive_quantity"] == 1
    assert result.summary["sign_checks_clean"]["c_invoice_positive_quantity"] == 1


def test_return_with_no_matching_purchase_is_flagged(config):
    lines = [
        line("1", "10001", 5, 2.0, "2010-01-01 10:00"),
        line("C2", "10001", -1, 2.0, "2010-01-05 10:00"),  # bought earlier: matched
        line("C3", "10002", -1, 3.0, "2010-01-05 10:00"),  # never bought: unmatched
        line("C4", "10003", -1, 3.0, "2010-01-05 10:00"),  # bought only later: unmatched
        line("5", "10003", 1, 3.0, "2010-01-06 10:00"),
    ]
    result = clean(lines, config)
    tx = result.transactions.set_index("invoice")
    assert not tx.loc["C2", "is_unmatched_return"]
    assert tx.loc["C3", "is_unmatched_return"]
    assert tx.loc["C4", "is_unmatched_return"]
    assert result.summary["returns_with_no_matching_purchase"]["lines"] == 2


# --- confirmed errors ------------------------------------------------------
def test_large_order_cancelled_minutes_later_is_removed(config):
    lines = [
        line("1", "23843", 80995, 2.08, "2011-12-09 09:15"),
        line("C2", "23843", -80995, 2.08, "2011-12-09 09:27"),
        line("3", "10001", 1, 5.0, "2011-12-09 10:00"),
    ]
    result = clean(lines, config)
    assert len(result.tables["confirmed_errors"]) == 1
    assert list(result.transactions["invoice"]) == ["3"]


def test_refund_under_code_m_cancels_a_product_order(config):
    """The picnic basket case: a £38,970 order refunded under M three minutes later.
    The error pair goes; the small-basket order, its return and the real one-basket
    order stay.
    """
    c = 15098
    lines = [
        line("556442", "22502", 60, 4.95, "2011-06-10 15:22", c, "PICNIC BASKET WICKER SMALL"),
        line("556444", "22502", 60, 649.50, "2011-06-10 15:28", c, "PICNIC BASKET 60 PIECES"),
        line("C556445", "M", -1, 38970.0, "2011-06-10 15:31", c, "Manual"),
        line("556446", "22502", 1, 649.50, "2011-06-10 15:33", c, "PICNIC BASKET 60 PIECES"),
        line("C556448", "22502", -60, 4.95, "2011-06-10 15:39", c, "PICNIC BASKET WICKER SMALL"),
    ]
    result = clean(lines, config)
    pairs = result.tables["confirmed_errors"]
    assert len(pairs) == 1
    assert pairs.iloc[0]["purchase_invoice"] == "556444"
    assert pairs.iloc[0]["refund_invoice"] == "C556445"
    assert pairs.iloc[0]["refund_code"] == "M"
    assert sorted(result.transactions["invoice"]) == ["556442", "556446", "C556448"]
    assert result.transactions["revenue"].sum() == pytest.approx(649.50)


def test_refund_after_the_window_is_a_real_return(config):
    lines = [
        line("1", "10001", 100, 20.0, "2010-01-01 10:00"),
        line("C2", "10001", -100, 20.0, "2010-01-01 11:01"),  # 61 minutes later
    ]
    result = clean(lines, config)
    assert result.tables["confirmed_errors"].empty
    assert len(result.transactions) == 2


def test_small_order_cancelled_quickly_is_kept(config):
    lines = [
        line("1", "10001", 100, 9.99, "2010-01-01 10:00"),  # £999, below £1,000
        line("C2", "10001", -100, 9.99, "2010-01-01 10:05"),
    ]
    result = clean(lines, config)
    assert result.tables["confirmed_errors"].empty
    assert len(result.transactions) == 2


def test_refund_before_the_purchase_is_not_matched(config):
    lines = [
        line("C1", "M", -1, 2000.0, "2010-01-01 09:59"),
        line("2", "10001", 100, 20.0, "2010-01-01 10:00"),
    ]
    result = clean(lines, config)
    assert result.tables["confirmed_errors"].empty


def test_same_code_refund_preferred_and_each_refund_used_once(config):
    lines = [
        line("1", "10001", 100, 20.0, "2010-01-01 10:00"),
        line("C2", "M", -1, 2000.0, "2010-01-01 10:01"),
        line("C3", "10001", -100, 20.0, "2010-01-01 10:02"),
    ]
    result = clean(lines, config)
    pairs = result.tables["confirmed_errors"]
    assert list(pairs["refund_invoice"]) == ["C3"]
    review = result.tables["credit_review"]
    assert list(review["credit_invoice"]) == ["C2"]
    assert not review.iloc[0]["removed_as_confirmed_error"]


def test_different_customer_refund_is_not_matched(config):
    lines = [
        line("1", "10001", 100, 20.0, "2010-01-01 10:00", customer=1),
        line("C2", "M", -1, 2000.0, "2010-01-01 10:01", customer=2),
    ]
    assert clean(lines, config).tables["confirmed_errors"].empty


# --- duplicates ------------------------------------------------------------
def test_exact_duplicates_are_kept_and_counted(config):
    dup = line("1", "10001", 1, 1.95, "2010-01-01 10:00")
    result = clean([dup, dict(dup), line("1", "10002", 1, 3.75, "2010-01-01 10:00")], config)
    assert len(result.transactions) == 3
    assert result.summary["exact_duplicates_kept"]["extra_copies"] == 1
    assert result.summary["exact_duplicates_kept"]["revenue"] == pytest.approx(1.95)


# --- stock codes -----------------------------------------------------------
def test_non_product_codes_removed_and_sp1002_kept(config):
    lines = [
        line("1", "10001", 1, 5.0, "2010-01-01 10:00"),
        line("1", "POST", 1, 18.0, "2010-01-01 10:00"),
        line("1", "SP1002", 1, 5.0, "2010-01-01 10:00"),
        line("C2", "D", -1, 3.0, "2010-01-02 10:00"),
    ]
    result = clean(lines, config)
    assert sorted(result.transactions["stock_code"]) == ["10001", "SP1002"]
    assert sorted(result.tables["removed_codes"]["stock_code"]) == ["D", "POST"]


def test_unknown_odd_code_stops_the_pipeline(config):
    lines = [line("1", "AMAZONFEE", 1, 5.0, "2010-01-01 10:00")]
    with pytest.raises(DataValidationError, match="AMAZONFEE"):
        clean(lines, config)


def test_codes_upper_cased_only_when_descriptions_match(config):
    lines = [
        line("1", "85123A", 1, 2.0, "2010-01-01 10:00", description="WHITE HEART"),
        line("2", "85123a", 1, 2.0, "2010-01-02 10:00", description="white  heart"),
        line("3", "79070B", 1, 2.0, "2010-01-01 10:00", description="CAKE TINS"),
        line("4", "79070b", 1, 2.0, "2010-01-02 10:00", description="PHOTO ALBUM"),
    ]
    result = clean(lines, config)
    codes = result.transactions.set_index("invoice")["stock_code"]
    assert codes["2"] == "85123A"
    assert codes["4"] == "79070b"
    report = result.tables["stock_code_case"].set_index("stock_code")["decision"]
    assert report["85123a"] == "converted: descriptions match"
    assert report["79070b"] == "kept: descriptions differ"


def test_stock_code_whitespace_is_stripped(config):
    result = clean([line("1", "47503J ", 1, 2.0, "2010-01-01 10:00")], config)
    assert result.transactions.iloc[0]["stock_code"] == "47503J"


# --- prices, types, flags --------------------------------------------------
def test_zero_price_lines_dropped(config):
    lines = [
        line("1", "10001", 12540, 0.0, "2010-01-01 10:00"),
        line("2", "10001", 1, 2.0, "2010-01-01 10:00"),
    ]
    result = clean(lines, config)
    assert list(result.transactions["invoice"]) == ["2"]


def test_wrong_column_type_stops_the_pipeline(config):
    raw = make_raw([line("1", "10001", 1, 2.0, "2010-01-01 10:00")])
    raw["Quantity"] = raw["Quantity"].astype("float64")
    with pytest.raises(DataValidationError, match="quantity"):
        clean_transactions(raw, config)


def test_bulk_line_flag_uses_the_quantity_threshold(config):
    lines = [
        line("1", "10001", 499, 1.0, "2010-01-01 10:00"),
        line("2", "10001", 500, 1.0, "2010-01-01 10:00"),
    ]
    tx = clean(lines, config).transactions.set_index("invoice")
    assert not tx.loc["1", "is_bulk_line"]
    assert tx.loc["2", "is_bulk_line"]


# --- step log --------------------------------------------------------------
def test_step_log_adds_up_and_reports_customers_who_disappear(config):
    lines = [
        line("1", "10001", 2, 5.0, "2010-01-01 10:00", customer=1),
        line("2", "POST", 1, 18.0, "2010-01-01 10:00", customer=2),  # only postage
        line("3", "10001", 1, 5.0, "2010-01-01 10:00", customer=None),
    ]
    result = clean(lines, config)
    steps = result.steps
    assert (steps["rows_left"].shift(1) - steps["rows_removed"]).iloc[1:].tolist() == \
        steps["rows_left"].iloc[1:].tolist()
    revenue_check = steps["net_revenue_left"].shift(1) - steps["revenue_removed"]
    assert revenue_check.iloc[1:].round(2).tolist() == steps["net_revenue_left"].iloc[1:].tolist()
    assert steps["rows_left"].iloc[-1] == len(result.transactions)
    assert step(result, "Remove non-product codes")["customers_lost"] == 1
    lost = result.tables["customers_removed"]
    assert lost.to_dict("records") == [{"customer_id": 2, "step": "Remove non-product codes"}]
