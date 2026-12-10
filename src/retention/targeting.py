"""Who to contact: compare targeting strategies on "revenue at risk covered".

Revenue at risk covered = previous-180-day net spend (floored at 0) of the chosen
customers who churned / the same for every customer who churned. A high score shows the
list finds customers who were about to leave; it does not show that contacting them works.
"""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import brentq  # noqa: E402
from scipy.stats import norm  # noqa: E402

from retention.churn import ChurnRun, design  # noqa: E402
from retention.features import FEATURE_COLUMNS, build_features  # noqa: E402
from retention.segments import assign_segments  # noqa: E402
from retention.value import ValueRun, spend_if_buy  # noqa: E402

MODEL = "Model: churn probability x spend if they buy"
TARGET = "Churn probability x 180-day spend"   # used for the target list (chosen on validation)


def target_score(churn_p: np.ndarray, net_spend_180d: np.ndarray) -> np.ndarray:
    """Score that orders the target list: churn probability x previous-180-day net spend."""
    return churn_p * net_spend_180d


def strategy_scores(panel: pd.DataFrame, churn_p: np.ndarray, spend: np.ndarray,
                    seed: int) -> dict[str, np.ndarray]:
    """Higher score = contacted first."""
    net = panel["net_spend"].to_numpy(float)
    return {
        MODEL: churn_p * spend,
        "Random": np.random.default_rng(seed).uniform(size=len(panel)),
        "Longest inactive": panel["recency_days"].to_numpy(float),
        "Biggest spenders (180 days)": net,
        "Churn probability only": churn_p,
        TARGET: target_score(churn_p, net),
    }


def top_k(panel: pd.DataFrame, scores: np.ndarray, k: int) -> np.ndarray:
    """Mask of the k highest scores at each cutoff (ties broken by customer ID)."""
    cutoff = pd.factorize(panel["as_of"])[0]
    order = np.lexsort((panel["customer_id"].to_numpy(), -scores, cutoff))
    rank = np.empty(len(panel), int)
    rank[order] = pd.Series(cutoff[order]).groupby(cutoff[order]).cumcount().to_numpy()
    return rank < k


def coverage(panel: pd.DataFrame, chosen: np.ndarray, weight: np.ndarray | None = None) -> float:
    """Revenue at risk covered, pooled over the panel's cutoffs."""
    at_risk = panel["net_spend"].to_numpy(float) * panel["churned"].to_numpy(bool)
    w = np.ones(len(panel)) if weight is None else weight
    total = float((at_risk * w).sum())
    return float((at_risk * chosen * w).sum()) / total if total else 0.0


def coverage_interval(panel: pd.DataFrame, chosen: np.ndarray, n: int, seed: int,
                      level: float) -> tuple[float, float]:
    """Customer-bootstrap interval for coverage of a fixed list."""
    codes, uniques = pd.factorize(panel["customer_id"])
    rng = np.random.default_rng(seed)
    draws = [coverage(panel, chosen, np.bincount(rng.integers(0, len(uniques), len(uniques)),
                                                 minlength=len(uniques))[codes])
             for _ in range(n)]
    tail = (1 - level) / 2 * 100
    return float(np.percentile(draws, tail)), float(np.percentile(draws, 100 - tail))


def compare_strategies(panel: pd.DataFrame, churn_p: np.ndarray, spend: np.ndarray,
                       config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table at capacity (with intervals) and the coverage curve for every strategy."""
    t, b = config["targeting"], config["churn"]["bootstrap"]
    rows, curve = [], []
    for name, scores in strategy_scores(panel, churn_p, spend, t["random_seed"]).items():
        for k in range(t["curve"]["start"], t["curve"]["stop"] + 1, t["curve"]["step"]):
            curve.append({"strategy": name, "contacts": k,
                          "coverage": coverage(panel, top_k(panel, scores, k))})
        chosen = top_k(panel, scores, t["capacity"])
        low, high = coverage_interval(panel, chosen, b["n"], b["seed"], b["level"])
        at_risk = panel["net_spend"] * panel["churned"]
        rows.append({
            "strategy": name, "contacts_per_cutoff": t["capacity"],
            "revenue_at_risk_covered": coverage(panel, chosen), "low": low, "high": high,
            "covered_pounds_per_cutoff": float(at_risk[chosen].sum()) / panel["as_of"].nunique(),
            "share_of_contacted_who_churned": float(panel["churned"][chosen].mean()),
        })
    table = pd.DataFrame(rows).sort_values("revenue_at_risk_covered", ascending=False)
    return table.reset_index(drop=True), pd.DataFrame(curve)


def coverage_chart(curve: pd.DataFrame, table: pd.DataFrame, capacity: int, title: str,
                   path: Path) -> Path:
    """Coverage against number of contacts, with the interval at capacity."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, d in curve.groupby("strategy", sort=False):
        line, = ax.plot(d["contacts"], d["coverage"], label=name)
        row = table.set_index("strategy").loc[name]
        ax.errorbar(capacity, row["revenue_at_risk_covered"], color=line.get_color(), capsize=4,
                    yerr=[[row["revenue_at_risk_covered"] - row["low"]],
                          [row["high"] - row["revenue_at_risk_covered"]]], fmt="o")
    ax.axvline(capacity, color="grey", linestyle="--", linewidth=1)
    ax.set(xlabel="Customers contacted per cutoff", ylabel="Revenue at risk covered",
           title=title, ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)
    return path


def minimum_detectable_effect(control_rate: float, n: int, alpha: float, power: float) -> float:
    """Smallest rise in a rate that a two-sided two-proportion z-test detects with this power."""
    z = norm.ppf(1 - alpha / 2)

    def shortfall(d: float) -> float:
        p2 = control_rate + d
        pooled = (control_rate + p2) / 2
        se0 = np.sqrt(2 * pooled * (1 - pooled) / n)
        se1 = np.sqrt((control_rate * (1 - control_rate) + p2 * (1 - p2)) / n)
        return norm.cdf((d - z * se0) / se1) - power

    return float(brentq(shortfall, 1e-6, 1 - control_rate - 1e-6))


def score_customers(tx: pd.DataFrame, churn: ChurnRun, value: ValueRun,
                    config: dict[str, Any]) -> pd.DataFrame:
    """Every customer active in the last 180 days, scored the day after the last transaction
    and ranked by churn probability x 180-day spend. The top `capacity` form the target list.
    value_at_risk_90d is kept for information only."""
    f = config["features"]
    as_of = tx["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    features = build_features(tx, as_of, f["lookback_days"], f["recent_days"], f["home_country"])
    panel = features.reset_index()
    churn_p = churn.model.predict_proba(design(panel, FEATURE_COLUMNS))[:, 1]
    spend = spend_if_buy(value.chosen, value.model, panel)
    out = pd.DataFrame({
        "customer_id": panel["customer_id"],
        "segment": assign_segments(features, config["segments"]).to_numpy(),
        "churn_probability": churn_p, "spend_if_buy_90d": spend,
        "value_at_risk_90d": churn_p * spend,
        "target_score": target_score(churn_p, panel["net_spend"].to_numpy(float)),
        "recency_days": panel["recency_days"],
        "orders": panel["orders"], "net_spend_180d": panel["net_spend"],
    }).sort_values(["target_score", "customer_id"], ascending=[False, True])
    out = out.reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out.insert(1, "scored_as_of", as_of.strftime("%Y-%m-%d"))
    out["on_target_list"] = out["rank"] <= config["targeting"]["capacity"]
    return out


def experiment_doc(design_: dict[str, Any]) -> str:
    """Markdown for docs/EXPERIMENT.md. Numbers come from reports/experiment.json."""
    d = design_
    return "\n".join([
        "# Retention contact experiment (A/B test)",
        "",
        "_Generated by `python -m retention.pipeline` from `reports/experiment.json`._",
        "",
        "The churn model finds customers who are likely to leave. It does not show that "
        "contacting them changes anything. Only a randomised test can show that.",
        "",
        "## Hypothesis",
        "Contacting customers on the target list raises the share who buy again within "
        "90 days, compared with not contacting them.",
        "",
        "## Design",
        f"- Take the {d['list_size']} customers on `reports/target_list.csv`.",
        f"- Randomly split them: {d['group_size']} contacted (treatment), {d['group_size']} not "
        "contacted (control). Randomise within segment so both groups look alike.",
        "- The control group gets no retention contact for 90 days. Normal marketing continues "
        "for both groups.",
        "",
        "## Metric",
        "- Primary: share of customers with a purchase in the 90 days after contact "
        "(the opposite of the churn label).",
        "- Secondary: net spend in those 90 days (noisy, so only descriptive at this size).",
        "- Analysis: two-sided two-proportion z-test, decided before the test starts.",
        "",
        "## Smallest detectable effect",
        f"- Expected control purchase rate: {d['control_purchase_rate']:.1%} (1 minus the "
        f"actual churn of the top {d['list_size']} by churn probability x 180-day spend "
        "at the test cutoff).",
        f"- With {d['group_size']} vs {d['group_size']}, alpha {d['alpha']} and "
        f"{d['power']:.0%} power, the smallest rise we can reliably detect is "
        f"**{d['minimum_detectable_effect']:.1%} points** "
        f"({d['control_purchase_rate']:.1%} to "
        f"{d['control_purchase_rate'] + d['minimum_detectable_effect']:.1%}).",
        "- Smaller real effects would likely be missed. Repeating the test over several "
        "months and pooling the results increases the sample.",
        "",
        "## What we would report",
        "The difference in purchase rate with its 95% interval, and the revenue at risk "
        "covered by the list. Any money figure is the spend difference between groups, "
        "never a figure taken from the model alone.",
        "",
    ])


def run_targeting(tx: pd.DataFrame, churn: ChurnRun, value: ValueRun,
                  config: dict[str, Any]) -> list[Path]:
    """Validation, then one test run; target list; experiment design."""
    reports, t, e = config["paths"]["reports_dir"], config["targeting"], config["experiment"]
    written = []
    results = {}
    for stage, churn_p, spend in (
        ("validation", churn.validation_p, value.validation_spend_if_buy),
        ("test", churn.test_p, value.test_spend_if_buy),
    ):
        table, curve = compare_strategies(churn.panels[stage], churn_p, spend, config)
        results[stage] = table
        for name, frame in ((f"targeting_{stage}.csv", table),
                            (f"targeting_curve_{stage}.csv", curve)):
            frame.to_csv(reports / name, index=False, lineterminator="\n", float_format="%.6f")
            written.append(reports / name)
        written.append(coverage_chart(curve, table, t["capacity"],
                                      f"Revenue at risk covered, {stage}",
                                      reports / f"targeting_{stage}.png"))

    scores = score_customers(tx, churn, value, config)
    scores_path = config["paths"]["clean_dir"] / "customer_scores.parquet"
    scores.to_parquet(scores_path, index=False)
    targets = scores[scores["on_target_list"]].drop(columns="on_target_list")
    targets.to_csv(reports / "target_list.csv", index=False, lineterminator="\n",
                   float_format="%.6f")
    written += [scores_path, reports / "target_list.csv"]

    test = churn.panels["test"]
    listed = top_k(test, target_score(churn.test_p, test["net_spend"].to_numpy(float)),
                   e["group_size"] * 2)
    control_rate = 1 - float(test["churned"][listed].mean())
    design_ = {"list_size": e["group_size"] * 2, "group_size": e["group_size"],
               "alpha": e["alpha"], "power": e["power"], "control_purchase_rate": control_rate,
               "minimum_detectable_effect": minimum_detectable_effect(
                   control_rate, e["group_size"], e["alpha"], e["power"])}
    (reports / "experiment.json").write_text(json.dumps(design_, indent=2, sort_keys=True) + "\n",
                                             encoding="utf-8")
    config["paths"]["experiment_doc"].write_text(experiment_doc(design_), encoding="utf-8")
    return written + [reports / "experiment.json", config["paths"]["experiment_doc"]]
