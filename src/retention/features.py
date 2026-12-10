"""Customer features and churn labels at a cutoff date.

Features use only rows before `as_of`. Labels use only rows from `as_of` onwards.
An order is a purchase invoice. Returns never count as an order, never reset recency
and never make a customer retained.
"""

import pandas as pd

DAY = pd.Timedelta(days=1)

FEATURE_COLUMNS = [
    "recency_days",
    "orders",
    "net_spend",
    "avg_order_value",
    "products",
    "median_gap_days",
    "recency_gap_ratio",
    "spend_recent",
    "spend_previous",
    "orders_recent",
    "orders_previous",
    "return_rate",
    "is_bulk_buyer",
    "is_uk",
    "is_single_order",
]


def in_window(tx: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Rows with start <= invoice_date < end."""
    return tx[(tx["invoice_date"] >= start) & (tx["invoice_date"] < end)]


def purchases(tx: pd.DataFrame) -> pd.DataFrame:
    """Purchase lines only (returns removed)."""
    return tx[~tx["is_return"]]


def net_spend_by_customer(tx: pd.DataFrame, ids: pd.Index) -> pd.Series:
    """Purchases minus returns per customer, floored at 0."""
    net = tx.groupby("customer_id")["revenue"].sum()
    return net.reindex(ids, fill_value=0.0).clip(lower=0.0)


def orders_by_customer(tx: pd.DataFrame, ids: pd.Index) -> pd.Series:
    """Number of purchase invoices per customer."""
    counts = purchases(tx).groupby("customer_id")["invoice"].nunique()
    return counts.reindex(ids, fill_value=0).astype("int64")


def median_gaps(buys: pd.DataFrame) -> pd.Series:
    """Median days between distinct purchase days, for customers with 2+ purchase days."""
    days = (
        buys.assign(day=buys["invoice_date"].dt.normalize())
        .drop_duplicates(["customer_id", "day"])
        .sort_values(["customer_id", "day"])
    )
    gap = days.groupby("customer_id")["day"].diff() / DAY
    return gap.groupby(days["customer_id"]).median().dropna()


def build_features(
    tx: pd.DataFrame,
    as_of: pd.Timestamp | str,
    lookback_days: int,
    recent_days: int = 90,
    home_country: str = "United Kingdom",
) -> pd.DataFrame:
    """One row per customer with a purchase in [as_of - lookback_days, as_of).

    Every feature is measured inside that window. Customers with one purchase day get
    the window's median gap of repeat customers.
    """
    as_of = pd.Timestamp(as_of)
    start = as_of - pd.Timedelta(days=lookback_days)
    split = as_of - pd.Timedelta(days=recent_days)
    window = in_window(tx, start, as_of)
    buys = purchases(window)
    by_customer = buys.groupby("customer_id")
    ids = pd.Index(sorted(buys["customer_id"].unique()), name="customer_id")

    out = pd.DataFrame(index=ids)
    purchase_value = by_customer["revenue"].sum()
    returned = -window[window["is_return"]].groupby("customer_id")["revenue"].sum()
    returned = returned.reindex(ids, fill_value=0.0)

    out["recency_days"] = (as_of - by_customer["invoice_date"].max()) / DAY
    out["orders"] = by_customer["invoice"].nunique()
    out["net_spend"] = net_spend_by_customer(window, ids)
    out["avg_order_value"] = purchase_value / out["orders"]
    out["products"] = by_customer["stock_code"].nunique()
    gaps = median_gaps(buys)
    fill = float(gaps.median()) if len(gaps) else float(lookback_days)
    out["median_gap_days"] = gaps.reindex(ids).fillna(fill)
    out["recency_gap_ratio"] = out["recency_days"] / out["median_gap_days"]
    recent, previous = in_window(window, split, as_of), in_window(window, start, split)
    out["spend_recent"] = net_spend_by_customer(recent, ids)
    out["spend_previous"] = net_spend_by_customer(previous, ids)
    out["orders_recent"] = orders_by_customer(recent, ids)
    out["orders_previous"] = orders_by_customer(previous, ids)
    out["return_rate"] = returned / purchase_value
    out["is_bulk_buyer"] = by_customer["is_bulk_line"].any()
    out["is_uk"] = by_customer["country"].last() == home_country
    out["is_single_order"] = out["orders"] == 1
    return out[FEATURE_COLUMNS]


def build_labels(
    tx: pd.DataFrame,
    as_of: pd.Timestamp | str,
    horizon_days: int,
    customer_ids: pd.Index | None = None,
) -> pd.DataFrame:
    """Churn label and next-period spend from rows in [as_of, as_of + horizon_days).

    churned = no purchase in the window (a return alone does not count).
    spend_90d = net spend in the window, floored at 0.
    `customer_ids` defaults to every customer with a purchase before `as_of`.
    """
    as_of = pd.Timestamp(as_of)
    if customer_ids is None:
        customer_ids = purchases(tx[tx["invoice_date"] < as_of])["customer_id"].unique()
    ids = pd.Index(sorted(customer_ids), name="customer_id")
    window = in_window(tx, as_of, as_of + pd.Timedelta(days=horizon_days))
    bought = purchases(window)["customer_id"].unique()
    labels = pd.DataFrame(index=ids)
    labels["churned"] = ~ids.isin(bought)
    labels["spend_90d"] = net_spend_by_customer(window, ids)
    return labels
