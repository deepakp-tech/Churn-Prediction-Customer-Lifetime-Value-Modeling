"""K-Means on recency, orders and spend, as supporting analysis next to the RFM rules.

The dashboard keeps the RFM rules. Clusters are named from their actual averages,
never by cluster ID.
"""

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from retention.churn import ChurnRun

CLUSTER_COLUMNS = ["recency_days", "orders", "net_spend"]


def scaled(fit_on: pd.DataFrame) -> Pipeline:
    """log1p then standardise, fitted on the training cutoffs."""
    return make_pipeline(FunctionTransformer(np.log1p), StandardScaler()).fit(
        fit_on[CLUSTER_COLUMNS].astype(float))


def stability(X: np.ndarray, k: int, seeds: int) -> float:
    """Mean adjusted Rand index between all pairs of single-start runs with different seeds."""
    labels = [KMeans(k, n_init=1, random_state=s).fit_predict(X) for s in range(seeds)]
    return float(np.mean([adjusted_rand_score(a, b)
                          for a, b in itertools.combinations(labels, 2)]))


def choose_k(table: pd.DataFrame, min_stability: float) -> int:
    """Highest silhouette among k with stability >= min_stability; else the most stable k."""
    stable = table[table["stability_ari"] >= min_stability]
    pool, column = (stable, "silhouette") if len(stable) else (table, "stability_ari")
    return int(pool.sort_values([column, "k"], ascending=[False, True]).iloc[0]["k"])


def name_clusters(averages: pd.DataFrame, rules: dict[str, Any], spend_split: float
                  ) -> dict[int, str]:
    """Readable names from each cluster's average recency, orders and spend.

    Recent / Cooling / Lapsed = average recency within 30 / within 60 / over 60 days;
    frequent = average orders at the loyal threshold or more;
    high-spend = average spend above the overall average.
    """
    names = {}
    for cluster, row in averages.iterrows():
        when = ("Recent" if row["recency_days"] <= rules["champion_max_recency"]
                else "Cooling" if row["recency_days"] <= rules["active_max_recency"]
                else "Lapsed")
        how_often = ("frequent" if row["orders"] >= rules["loyal_min_orders"]
                     else "few orders" if row["orders"] >= 1.5 else "one-off")
        spend = "high-spend" if row["net_spend"] >= spend_split else "below-average spend"
        names[cluster] = f"{when}, {how_often}, {spend}"
    counts = pd.Series(names).value_counts()
    for cluster, name in names.items():
        if counts[name] > 1:
            names[cluster] = f"{name} (avg £{averages.loc[cluster, 'net_spend']:,.0f})"
    return names


def compare_with_rfm(panels: dict[str, pd.DataFrame], groups: dict[str, dict[str, pd.Series]]
                     ) -> pd.DataFrame:
    """Size, average spend and churn per group, for RFM rules and K-Means."""
    rows = []
    for method, by_stage in groups.items():
        train_share = by_stage["train"].value_counts(normalize=True)
        val = panels["validation"].assign(group=by_stage["validation"].to_numpy())
        g = val.groupby("group").agg(validation_rows=("customer_id", "size"),
                                     avg_net_spend_180d=("net_spend", "mean"),
                                     avg_recency_days=("recency_days", "mean"),
                                     avg_orders=("orders", "mean"),
                                     validation_churn=("churned", "mean"))
        g["train_share"] = train_share.reindex(g.index).fillna(0)
        g["validation_share"] = g["validation_rows"] / len(val)
        rows.append(g.reset_index().assign(method=method))
    cols = ["method", "group", "train_share", "validation_share", "validation_rows",
            "avg_recency_days", "avg_orders", "avg_net_spend_180d", "validation_churn"]
    return pd.concat(rows, ignore_index=True)[cols]


def run_clusters(churn: ChurnRun, config: dict[str, Any]) -> list[Path]:
    """Select k, fit, name, compare with RFM rules, save."""
    km, panels = config["kmeans"], churn.panels
    scaler = scaled(panels["train"])
    X = scaler.transform(panels["train"][CLUSTER_COLUMNS].astype(float))

    selection = []
    for k in km["k_values"]:
        labels = KMeans(k, n_init=10, random_state=km["seed"]).fit_predict(X)
        selection.append({"k": k,
                          "silhouette": float(silhouette_score(
                              X, labels, sample_size=km["silhouette_sample"],
                              random_state=km["seed"])),
                          "stability_ari": stability(X, k, km["stability_seeds"])})
    selection = pd.DataFrame(selection)
    k = choose_k(selection, km["min_stability"])

    model = KMeans(k, n_init=10, random_state=km["seed"]).fit(X)
    averages = panels["train"][CLUSTER_COLUMNS].groupby(model.labels_).mean()
    names = name_clusters(averages, config["segments"],
                          float(panels["train"]["net_spend"].mean()))

    def label(panel: pd.DataFrame) -> pd.Series:
        ids = model.predict(scaler.transform(panel[CLUSTER_COLUMNS].astype(float)))
        return pd.Series(ids, index=panel.index).map(names)

    clusters = {s: label(panels[s]) for s in ("train", "validation")}
    rfm = {s: panels[s]["segment"] for s in ("train", "validation")}
    comparison = compare_with_rfm(panels, {"RFM rules": rfm, "K-Means": clusters})
    crosstab = pd.crosstab(panels["validation"]["segment"], clusters["validation"])

    reports = config["paths"]["reports_dir"]
    written = [reports / "kmeans_selection.csv", reports / "kmeans_vs_rfm.csv",
               reports / "kmeans_rfm_crosstab.csv", reports / "kmeans.json"]
    selection.to_csv(written[0], index=False, lineterminator="\n", float_format="%.6f")
    comparison.to_csv(written[1], index=False, lineterminator="\n", float_format="%.6f")
    crosstab.to_csv(written[2], lineterminator="\n")
    written[3].write_text(json.dumps({
        "k": k, "rule": f"highest silhouette among k with mean pairwise ARI >= "
                        f"{km['min_stability']} over {km['stability_seeds']} seeds",
        "names": sorted(names.values()),
        "training_averages": {names[c]: {k: round(float(v), 2) for k, v in row.items()}
                              for c, row in averages.iterrows()},
        "use": "supporting analysis; the dashboard keeps the RFM rules",
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return written
