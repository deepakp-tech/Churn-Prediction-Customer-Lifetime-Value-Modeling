"""Phase 4 and 5 tests on small made-up data."""

import numpy as np
import pandas as pd
import pytest

from retention.targeting import (
    MODEL,
    coverage,
    experiment_doc,
    minimum_detectable_effect,
    strategy_scores,
    top_k,
)
from retention.value import (
    HALF_180,
    LAST_90,
    POISSON,
    RIDGE,
    LogRidge,
    capped_mae,
    choose_value_model,
    expected_spend,
)


def test_log_ridge_smearing_removes_back_transform_bias() -> None:
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.uniform(0, 5, 5000)})
    y = np.expm1(rng.normal(5, 1.2, 5000))           # log-normal spend, no signal in X
    naive = np.expm1(np.mean(np.log1p(y)))
    predicted = LogRidge().fit(X, y).predict(X)
    assert predicted.min() >= 0
    assert predicted.mean() == pytest.approx(y.mean(), rel=0.05)
    assert naive < 0.6 * y.mean()                     # without smearing it would be far too low


def test_capped_mae_caps_both_sides() -> None:
    assert capped_mae(np.array([0.0, 10_000]), np.array([50_000.0, 100]), cap=1000) == 950


def test_simpler_option_preferred_within_tolerance() -> None:
    mae = {LAST_90: 101.9, HALF_180: 120, RIDGE: 100, POISSON: 99.95}
    assert choose_value_model(mae, 0.02) == LAST_90
    assert choose_value_model({**mae, LAST_90: 103}, 0.02) == RIDGE


def test_expected_spend_multiplies_models_only() -> None:
    spend, p = np.array([100.0, 200]), np.array([0.25, 0.5])
    assert expected_spend(RIDGE, spend, p).tolist() == [75, 100]
    assert expected_spend(LAST_90, spend, p).tolist() == [100, 200]


def panel() -> pd.DataFrame:
    """Two cutoffs, four customers each."""
    return pd.DataFrame({
        "as_of": pd.to_datetime(["2011-01-01"] * 4 + ["2011-02-01"] * 4),
        "customer_id": [1, 2, 3, 4, 1, 2, 3, 5],
        "net_spend": [100.0, 300, 0, 600, 50, 200, 400, 100],
        "recency_days": [5.0, 90, 40, 10, 30, 20, 120, 60],
        "churned": [True, True, False, False, False, True, True, True],
    })


def test_top_k_picks_k_per_cutoff_with_id_tiebreak() -> None:
    p = panel()
    chosen = top_k(p, np.array([1, 5, 5, 0, 3, 2, 9, 1.0]), 2)
    assert p.loc[chosen, "customer_id"].tolist() == [2, 3, 1, 3]


def test_revenue_at_risk_covered() -> None:
    p = panel()                     # churned spend: 100 + 300 + 200 + 400 + 100 = 1,100
    chosen = p["customer_id"].isin([2, 3]).to_numpy()
    assert coverage(p, chosen) == pytest.approx((300 + 200 + 400) / 1100)


def test_strategies_rank_as_described() -> None:
    p = panel()
    churn_p = np.array([0.9, 0.1, 0.5, 0.2, 0.3, 0.6, 0.4, 0.8])
    spend = np.full(8, 10.0)
    s = strategy_scores(p, churn_p, spend, seed=1)
    assert len(s) == 6
    assert np.array_equal(s[MODEL], churn_p * 10)
    assert np.array_equal(s["Longest inactive"], p["recency_days"].to_numpy())


def test_minimum_detectable_effect() -> None:
    mde = minimum_detectable_effect(0.65, 150, 0.05, 0.80)
    assert 0.10 < mde < 0.20
    assert minimum_detectable_effect(0.65, 600, 0.05, 0.80) < mde


def test_experiment_doc_avoids_revenue_saved() -> None:
    doc = experiment_doc({"list_size": 300, "group_size": 150, "alpha": 0.05, "power": 0.8,
                          "control_purchase_rate": 0.65, "minimum_detectable_effect": 0.14})
    assert "revenue saved" not in doc.lower() and "150" in doc
