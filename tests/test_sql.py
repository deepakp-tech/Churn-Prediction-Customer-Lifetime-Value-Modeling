"""SQL analysis tests on small made-up data."""

from pathlib import Path

import pandas as pd
import pytest

from retention.sql_analysis import build_exports, check_exports, connect, run_queries
from retention.sql_findings import findings_markdown

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"


def line(invoice: str, customer: int, when: str, quantity: int, price: float = 10.0,
         code: str = "10001", country: str = "United Kingdom") -> dict:
    """One clean transaction line; negative quantity is a return."""
    return {"invoice": invoice, "stock_code": code, "description": f"ITEM {code}",
            "quantity": quantity, "invoice_date": pd.Timestamp(when), "price": price,
            "revenue": quantity * price, "customer_id": customer, "country": country,
            "is_return": quantity < 0, "is_unmatched_return": False,
            "is_bulk_line": quantity >= 500, "source_sheet": "S", "source_row": 0}


@pytest.fixture
def tx() -> pd.DataFrame:
    """Three customers over three months; the last month is incomplete."""
    rows = [
        line("1", 1, "2010-01-05", 10), line("1", 1, "2010-01-05", 2, code="10002"),
        line("C1", 1, "2010-01-20", -3),                     # return: not an order
        line("2", 2, "2010-01-10", 5, country="France"),
        line("3", 1, "2010-02-03", 4), line("4", 2, "2010-02-04", 1, country="France"),
        line("5", 3, "2010-02-20", 20, code="10002"),
        line("C2", 3, "2010-02-21", -20, code="10002"),      # full refund
        line("6", 1, "2010-03-01", 7),                       # incomplete last month
    ]
    out = pd.DataFrame(rows)
    out["source_row"] = range(len(out))
    out["customer_id"] = out["customer_id"].astype("Int64")
    return out


@pytest.fixture
def scores() -> pd.DataFrame:
    """Pipeline scores for two active customers."""
    return pd.DataFrame({"customer_id": pd.array([1, 2], dtype="Int64"),
                         "segment": ["Loyal", "Dormant"], "churn_probability": [0.2, 0.7],
                         "net_spend_180d": [180.0, 60.0], "target_score": [36.0, 42.0],
                         "on_target_list": [False, True], "rank": [2, 1],
                         "scored_as_of": ["2010-03-02", "2010-03-02"]})


@pytest.fixture
def results(tx, scores) -> dict[str, pd.DataFrame]:
    """All query results on the made-up data."""
    return run_queries(connect(tx, scores, SQL_DIR), SQL_DIR)


def test_sql_revenue_matches_pandas(tx, scores, results) -> None:
    monthly = results["01_monthly_revenue"]
    complete = tx[tx["invoice_date"] < "2010-03-01"]
    assert len(monthly) == 2                                  # March 2010 left out
    assert monthly["net_revenue"].sum() == pytest.approx(complete["revenue"].sum())
    assert results["04_top_customers"]["revenue_share"].iloc[-1] <= 1
    country = results["07_country"].query("level == 'Region'")
    assert country["net_revenue"].sum() == pytest.approx(tx["revenue"].sum())


def test_returns_are_not_orders(results) -> None:
    monthly = results["01_monthly_revenue"].set_index(
        pd.to_datetime(results["01_monthly_revenue"]["month"]))
    assert monthly.loc["2010-01-01", "orders"] == 2           # invoices 1 and 2, not C1
    assert monthly.loc["2010-02-01", "orders"] == 3           # 3, 4, 5, not C2
    assert monthly.loc["2010-01-01", "customers"] == 2


def test_cohort_label_and_segments_from_pipeline(results) -> None:
    cohorts = results["02_cohort_retention"]
    assert cohorts["cohort"].iloc[0] == "joined on or before January 2010"
    seg = results["03_segments"].set_index("segment")
    assert seg.loc["Dormant", "on_target_list"] == 1 and seg["customers"].sum() == 2


def test_export_keys_unique_and_linked(tx, scores) -> None:
    exports = build_exports(connect(tx, scores, SQL_DIR), SQL_DIR)
    assert len(exports["fact_sales"]) == len(tx)
    assert exports["fact_sales"]["revenue"].sum() == pytest.approx(tx["revenue"].sum())
    customers = exports["dim_customer"].set_index("customer_id")
    assert customers.loc[3, "segment"] == "Not active in last 180 days"
    assert bool(customers.loc[2, "on_target_list"]) and customers.loc[1, "orders"] == 3
    assert len(exports["dim_date"]) == 56                     # 5 Jan to 1 Mar 2010


def test_broken_exports_are_caught(tx, scores) -> None:
    exports = build_exports(connect(tx, scores, SQL_DIR), SQL_DIR)
    duplicated = {**exports, "dim_product": pd.concat([exports["dim_product"]] * 2)}
    with pytest.raises(AssertionError, match="not unique"):
        check_exports(duplicated)
    orphan = {**exports, "dim_customer": exports["dim_customer"].iloc[1:]}
    with pytest.raises(AssertionError, match="no match in dim_customer"):
        check_exports(orphan)


def test_findings_readme_has_every_query(results) -> None:
    text = findings_markdown(results, SQL_DIR)
    assert text.count("**Finding:**") == 8 and "revenue saved" not in text.lower()
