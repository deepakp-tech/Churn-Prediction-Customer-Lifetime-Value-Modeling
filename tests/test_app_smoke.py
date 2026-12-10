"""Smoke tests for the current Streamlit dashboard (app.py).

They prove the app runs end to end in a fresh environment: no exceptions,
no st.error messages, all three tabs present, pounds instead of dollars,
and the SHAP explanation renders for every example customer.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"
TIMEOUT_SECONDS = 120
EXAMPLE_CUSTOMERS = ["12347", "14646", "12349", "12350"]
SHAP_HEADING = "Why this prediction? (SHAP Waterfall)"


def run_app(customer_id: str | None = None) -> AppTest:
    """Run the app once, optionally with a customer ID typed into the search box."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=TIMEOUT_SECONDS)
    at.run()
    if customer_id is not None:
        at.text_input(key="customer_search").set_value(customer_id).run()
    return at


def assert_no_errors(at: AppTest) -> None:
    """Fail if the app raised an exception or showed an st.error message."""
    assert not at.exception, [e.message for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_app_loads_with_three_tabs() -> None:
    """The app starts cleanly and shows its three tabs."""
    at = run_app()
    assert_no_errors(at)
    assert len(at.tabs) == 3


def test_money_is_shown_in_pounds() -> None:
    """KPI cards use £ and never $."""
    at = run_app()
    markdown = " ".join(m.value for m in at.markdown)
    assert "£" in markdown
    assert "$" not in markdown


@pytest.mark.parametrize("customer_id", EXAMPLE_CUSTOMERS)
def test_customer_lookup_shows_shap(customer_id: str) -> None:
    """Each example customer is found and gets a SHAP explanation."""
    at = run_app(customer_id)
    assert_no_errors(at)
    assert not at.warning, [w.value for w in at.warning]
    subheaders = [s.value for s in at.subheader]
    assert SHAP_HEADING in subheaders
