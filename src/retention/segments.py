"""Rule-based customer segments. First match wins; thresholds come from config.yaml."""

from typing import Any

import numpy as np
import pandas as pd

SEGMENTS = ["Champions", "Loyal", "Developing", "Recent one-time", "Slowing regulars", "Dormant"]


def assign_segments(features: pd.DataFrame, rules: dict[str, Any]) -> pd.Series:
    """One segment per customer, using recency, orders and net spend at one cutoff."""
    recency, orders, spend = (
        features["recency_days"], features["orders"], features["net_spend"]
    )
    top_spend = spend >= spend.quantile(rules["champion_spend_quantile"])
    active = recency <= rules["active_max_recency"]
    conditions = [
        (recency <= rules["champion_max_recency"])
        & (orders >= rules["champion_min_orders"]) & top_spend,
        active & (orders >= rules["loyal_min_orders"]),
        active & (orders == rules["developing_orders"]),
        active & (orders == 1),
        ~active & (orders >= rules["loyal_min_orders"]),
        ~active & (orders >= 1) & (orders < rules["loyal_min_orders"]),
    ]
    segment = np.select(conditions, SEGMENTS, default="Unassigned")
    if (segment == "Unassigned").any():
        raise ValueError(f"{(segment == 'Unassigned').sum()} customers match no segment")
    return pd.Series(segment, index=features.index, name="segment")
