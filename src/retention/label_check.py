"""Check the churn label: do "churned" customers come back later, and how much does the
window length matter? Training and validation cutoffs only; the model is not changed."""

from pathlib import Path
from typing import Any

import pandas as pd

from retention.features import build_labels


def came_back_later(tx: pd.DataFrame, panel: pd.DataFrame, horizon: int, later: int) -> pd.Series:
    """For each panel row: did the customer buy in days horizon+1 .. later after the cutoff?"""
    flags = []
    for as_of, rows in panel.groupby("as_of"):
        start = pd.Timestamp(as_of) + pd.Timedelta(days=horizon)
        labels = build_labels(tx, start, later - horizon, pd.Index(rows["customer_id"]))
        flags.append(pd.Series(~labels.loc[rows["customer_id"], "churned"].to_numpy(),
                               index=rows.index))
    return pd.concat(flags).reindex(panel.index)


def churn_by_window(tx: pd.DataFrame, panel: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    """Churn label per panel row for each window length."""
    out = pd.DataFrame(index=panel.index)
    for days in windows:
        parts = []
        for as_of, rows in panel.groupby("as_of"):
            labels = build_labels(tx, as_of, days, pd.Index(rows["customer_id"]))
            parts.append(pd.Series(labels.loc[rows["customer_id"], "churned"].to_numpy(),
                                   index=rows.index))
        out[days] = pd.concat(parts)
    return out


def label_check(tx: pd.DataFrame, panels: dict[str, pd.DataFrame],
                config: dict[str, Any]) -> pd.DataFrame:
    """Both checks, per stage and pooled, as one long table."""
    horizon, lc = config["features"]["horizon_days"], config["label_check"]
    data_end = tx["invoice_date"].max()
    rows = []
    stages = {s: panels[s] for s in ("train", "validation")}
    stages["train + validation"] = pd.concat(stages.values(), ignore_index=True)
    for stage, panel in stages.items():
        if panel["as_of"].max() + pd.Timedelta(days=max(lc["windows"] + [lc["later_days"]])) \
                > data_end:
            raise AssertionError(f"{stage}: label check window ends after the data")
        churned = panel[panel["churned"]]
        back = came_back_later(tx, churned, horizon, lc["later_days"])
        groups = {"All churned": pd.Series(True, index=churned.index),
                  "Single-order": churned["is_single_order"],
                  "Repeat": ~churned["is_single_order"]}
        for group, mask in groups.items():
            rows.append({"check": f"churned at {horizon}d, bought in days "
                                  f"{horizon + 1}-{lc['later_days']}",
                         "stage": stage, "group": group, "window_days": horizon,
                         "rows": int(mask.sum()), "rate": float(back[mask].mean())})
        by_window = churn_by_window(tx, panel, lc["windows"])
        for days in lc["windows"]:
            rows.append({"check": "churn rate by window", "stage": stage, "group": "All",
                         "window_days": days, "rows": len(panel),
                         "rate": float(by_window[days].mean())})
    return pd.DataFrame(rows)


def run_label_check(tx: pd.DataFrame, panels: dict[str, pd.DataFrame],
                    config: dict[str, Any]) -> list[Path]:
    """Write reports/label_check.csv."""
    path = config["paths"]["reports_dir"] / "label_check.csv"
    label_check(tx, panels, config).to_csv(path, index=False, lineterminator="\n",
                                           float_format="%.6f")
    return [path]
