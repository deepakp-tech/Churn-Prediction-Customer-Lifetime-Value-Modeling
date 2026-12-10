"""Phase 3 tests: time windows, model choice rule and bootstrap intervals."""

import numpy as np
import pandas as pd
import pytest

from retention.churn import LOGISTIC, check_windows, choose_model, monthly_cutoffs
from retention.evaluate import bootstrap_metrics

START, END = pd.Timestamp("2009-12-01"), pd.Timestamp("2011-12-09 20:00")


def stages(test: str = "2011-09-01") -> dict[str, list[pd.Timestamp]]:
    """The project's cutoffs, with a movable test date."""
    return {
        "train": monthly_cutoffs("2010-06-01", "2010-12-01"),
        "validation": monthly_cutoffs("2011-03-01", "2011-06-01"),
        "test": [pd.Timestamp(test)],
    }


def test_monthly_cutoffs_are_first_of_month_inclusive() -> None:
    cutoffs = monthly_cutoffs("2010-06-01", "2010-12-01")
    assert len(cutoffs) == 7 and all(c.day == 1 for c in cutoffs)


def test_project_windows_pass() -> None:
    check_windows(stages(), 180, 90, START, END)


def test_outcome_window_overlapping_next_stage_fails() -> None:
    with pytest.raises(AssertionError, match="validation outcome window"):
        check_windows(stages(test="2011-08-01"), 180, 90, START, END)


def test_label_window_after_data_end_fails() -> None:
    with pytest.raises(AssertionError, match="Label window"):
        check_windows(stages(test="2011-10-01"), 180, 90, START, END)


def test_feature_window_before_data_start_fails() -> None:
    with pytest.raises(AssertionError, match="Feature window"):
        check_windows(stages(), 200, 90, START, END)


def test_logistic_kept_unless_boosting_wins_by_margin() -> None:
    assert choose_model({LOGISTIC: 0.70, "Boosting 1": 0.709}, 0.01) == LOGISTIC
    assert choose_model({LOGISTIC: 0.70, "Boosting 1": 0.72, "Boosting 2": 0.71}, 0.01) \
        == "Boosting 1"


def test_bootstrap_interval_contains_point_and_is_repeatable() -> None:
    rng = np.random.default_rng(1)
    customers = np.repeat(np.arange(300), 2)
    y = rng.integers(0, 2, 600)
    p = np.clip(y * 0.3 + rng.uniform(0, 0.7, 600), 0, 1)
    a = bootstrap_metrics(y, p, customers, 200, 7, 0.95)
    b = bootstrap_metrics(y, p, customers, 200, 7, 0.95)
    assert a == b
    for v in a.values():
        assert v["low"] <= v["value"] <= v["high"]
