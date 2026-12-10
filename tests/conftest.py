"""Small made-up transactions for the data tests. No real data is needed, so the
tests also run on GitHub Actions.
"""
from typing import Any

import pandas as pd
import pytest

SHEETS = ["S1", "S2"]

# Written out here, not read from config.yaml, so a config change can never quietly
# change what the tests check.
TEST_CONFIG: dict[str, Any] = {
    "raw": {"sheets": SHEETS},
    "cleaning": {
        "product_code_pattern": r"^\d{5}[A-Za-z]*$",
        "extra_product_codes": ["SP1002"],
        "non_product_codes": ["POST", "M", "D", "C2", "BANK CHARGES"],
        "confirmed_error": {"min_line_value": 1000, "window_minutes": 60},
        "credit_review": {"code": "M", "min_value": 1000},
        "bulk_line_min_quantity": 500,
    },
}


def line(
    invoice: str,
    code: str,
    quantity: int,
    price: float,
    when: str,
    customer: float | None = 12345,
    description: str | None = None,
    sheet: str = "S1",
    country: str = "United Kingdom",
) -> dict[str, Any]:
    """One raw invoice line, in the column names of the Excel file."""
    return {
        "Invoice": invoice,
        "StockCode": code,
        "Description": description if description is not None else f"ITEM {code}",
        "Quantity": quantity,
        "InvoiceDate": pd.Timestamp(when),
        "Price": price,
        "Customer ID": customer,
        "Country": country,
        "source_sheet": sheet,
    }


def make_raw(lines: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a raw frame with the same column types as the loader produces."""
    df = pd.DataFrame(lines)
    df = df.astype({
        "Invoice": "str",
        "StockCode": "str",
        "Description": "str",
        "Quantity": "int64",
        "Price": "float64",
        "Customer ID": "float64",
        "Country": "str",
        "source_sheet": "str",
    })
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["source_row"] = df.groupby("source_sheet").cumcount()
    return df


@pytest.fixture
def config() -> dict[str, Any]:
    """Cleaning rules for the tests."""
    return TEST_CONFIG
