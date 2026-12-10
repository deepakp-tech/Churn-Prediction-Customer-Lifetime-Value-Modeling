"""Tests for the XGBoost challenger and K-Means, on small made-up data."""

import numpy as np
import pandas as pd
import pytest

from retention.challenger import SETTINGS, sample_settings, split_validation
from retention.clusters import choose_k, name_clusters, stability

SPACE = {"max_depth": [2, 5], "learning_rate": [0.01, 0.1], "n_estimators": [100, 500],
         "min_child_weight": [5, 50], "subsample": [0.6, 1.0], "colsample_bytree": [0.6, 1.0],
         "reg_lambda": [1, 20]}
RULES = {"champion_max_recency": 30, "active_max_recency": 60, "loyal_min_orders": 3}


def test_random_search_is_repeatable_and_inside_the_space() -> None:
    a, b = sample_settings(SPACE, 30, 42), sample_settings(SPACE, 30, 42)
    assert a == b and len(a) == 30 and set(a[0]) == set(SETTINGS)
    for s in a:
        for key, (low, high) in SPACE.items():
            assert low <= s[key] <= high, key
    assert sample_settings(SPACE, 30, 1) != a


def test_tuning_cutoffs_must_come_before_comparison_cutoffs() -> None:
    panel = pd.DataFrame({"as_of": pd.to_datetime(["2011-03-01", "2011-04-01", "2011-05-01"]),
                          "customer_id": [1, 2, 3]})
    tune, compare = split_validation(panel, ["2011-03-01", "2011-04-01"], ["2011-05-01"])
    assert len(tune) == 2 and len(compare) == 1
    with pytest.raises(AssertionError, match="before"):
        split_validation(panel, ["2011-05-01"], ["2011-04-01"])
    with pytest.raises(AssertionError, match="validation cutoffs"):
        split_validation(panel, ["2011-03-01"], ["2011-06-01"])


def test_choose_k_balances_silhouette_and_stability() -> None:
    table = pd.DataFrame({"k": [3, 4, 5], "silhouette": [0.30, 0.35, 0.40],
                          "stability_ari": [0.99, 0.95, 0.60]})
    assert choose_k(table, 0.9) == 4                       # 5 has best silhouette but is unstable
    assert choose_k(table.assign(stability_ari=[0.5, 0.7, 0.6]), 0.9) == 4   # most stable


def test_clusters_named_from_averages_not_ids() -> None:
    averages = pd.DataFrame({"recency_days": [100, 10, 45, 12], "orders": [1.1, 9, 2.5, 1.8],
                             "net_spend": [200, 5000, 900, 300]}, index=[0, 1, 2, 3])
    names = name_clusters(averages, RULES, spend_split=1000)
    assert names == {0: "Lapsed, one-off, below-average spend",
                     1: "Recent, frequent, high-spend",
                     2: "Cooling, few orders, below-average spend",
                     3: "Recent, few orders, below-average spend"}
    swapped = name_clusters(averages.iloc[::-1].set_axis([0, 1, 2, 3]), RULES, 1000)
    assert sorted(swapped.values()) == sorted(names.values())


def test_duplicate_names_get_their_average_spend() -> None:
    averages = pd.DataFrame({"recency_days": [10, 12], "orders": [1, 1],
                             "net_spend": [100, 400]})
    names = name_clusters(averages, RULES, spend_split=1000)
    assert names[0].endswith("(avg £100)") and names[1].endswith("(avg £400)")


def test_well_separated_clusters_are_stable() -> None:
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 0.1, (100, 2)) for c in (0, 5, 10)])
    assert stability(X, 3, 5) == pytest.approx(1.0)
