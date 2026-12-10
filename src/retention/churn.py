"""Churn model: time-based panels, baselines, model choice on validation, one test."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from retention.evaluate import bootstrap_metrics, calibration_chart, paired_bootstrap_difference
from retention.features import FEATURE_COLUMNS, build_features, build_labels
from retention.segments import assign_segments

BASELINES = {
    "Baseline: base rate": [],
    "Baseline: recency": ["recency_days"],
    "Baseline: recency/gap": ["recency_gap_ratio"],
}
LOGISTIC = "Logistic regression"
RECENCY = "Baseline: recency"


@dataclass
class ChurnRun:
    """What later phases need: panels, the chosen model and its churn probabilities."""

    stages: dict[str, list[pd.Timestamp]]
    panels: dict[str, pd.DataFrame]
    chosen: str
    validation_p: np.ndarray   # chosen model fitted on training cutoffs only
    test_p: np.ndarray         # chosen model refitted on train + validation
    model: Any
    written: list[Path] = field(default_factory=list)


def monthly_cutoffs(start: str, end: str) -> list[pd.Timestamp]:
    """Cutoffs on the 1st of each month from start to end, inclusive."""
    return list(pd.date_range(start, end, freq="MS"))


def check_windows(
    stages: dict[str, list[pd.Timestamp]],
    lookback_days: int,
    horizon_days: int,
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
) -> None:
    """Fail unless each stage's outcome windows end before the next stage starts.

    Also fail if a feature window starts before the data or a label window ends after it.
    Stages must be given in time order.
    """
    horizon, lookback = pd.Timedelta(days=horizon_days), pd.Timedelta(days=lookback_days)
    names = list(stages)
    for earlier, later in zip(names, names[1:], strict=False):
        outcome_end, next_start = max(stages[earlier]) + horizon, min(stages[later])
        if outcome_end > next_start:
            raise AssertionError(
                f"{earlier} outcome window ends {outcome_end:%Y-%m-%d}, "
                f"after {later} starts {next_start:%Y-%m-%d}"
            )
    every = [c for cutoffs in stages.values() for c in cutoffs]
    if min(every) - lookback < data_start.normalize():
        raise AssertionError(f"Feature window starts before the data ({data_start:%Y-%m-%d})")
    if max(every) + horizon > data_end:
        raise AssertionError(f"Label window ends after the data ({data_end:%Y-%m-%d})")


def snapshot(tx: pd.DataFrame, as_of: pd.Timestamp, config: dict[str, Any]) -> pd.DataFrame:
    """Features, segment and labels for every active customer at one cutoff."""
    f = config["features"]
    features = build_features(tx, as_of, f["lookback_days"], f["recent_days"], f["home_country"])
    labels = build_labels(tx, as_of, f["horizon_days"], features.index)
    segment = assign_segments(features, config["segments"])
    table = features.join(segment).join(labels).reset_index()
    table.insert(1, "as_of", as_of)
    return table


def make_panel(
    tx: pd.DataFrame, cutoffs: list[pd.Timestamp], config: dict[str, Any]
) -> pd.DataFrame:
    """Stack snapshots for several cutoffs. A customer can appear once per cutoff."""
    return pd.concat([snapshot(tx, c, config) for c in cutoffs], ignore_index=True)


def candidate_models(config: dict[str, Any]) -> dict[str, tuple[list[str], Any]]:
    """Baselines, logistic regression on log features, and up to 3 boosting settings."""
    seed = config["churn"]["random_state"]

    def logistic() -> Any:
        return make_pipeline(
            FunctionTransformer(np.log1p), StandardScaler(), LogisticRegression(max_iter=2000)
        )

    models: dict[str, tuple[list[str], Any]] = {
        name: (cols, logistic() if cols else DummyClassifier(strategy="prior"))
        for name, cols in BASELINES.items()
    }
    models[LOGISTIC] = (FEATURE_COLUMNS, logistic())
    for i, setting in enumerate(config["churn"]["hgb_settings"][:3], start=1):
        models[f"Boosting {i}"] = (
            FEATURE_COLUMNS,
            HistGradientBoostingClassifier(**setting, early_stopping=False, random_state=seed),
        )
    return models


def design(panel: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Model input. The base-rate baseline uses all features but ignores them."""
    return panel[columns or FEATURE_COLUMNS].astype(float)


def fit_predict(
    columns: list[str], model: Any, train: pd.DataFrame, score: pd.DataFrame
) -> tuple[Any, np.ndarray]:
    """Fit on one panel and return churn probabilities for another."""
    model.fit(design(train, columns), train["churned"].astype(int))
    return model, model.predict_proba(design(score, columns))[:, 1]


def choose_model(pr_auc: dict[str, float], margin: float) -> str:
    """Logistic regression unless the best boosting model beats it by `margin` or more."""
    boosting = {name: v for name, v in pr_auc.items() if name.startswith("Boosting")}
    best = max(boosting, key=boosting.get) if boosting else None
    if best is not None and boosting[best] >= pr_auc[LOGISTIC] + margin:
        return best
    return LOGISTIC


def evaluate(panel: pd.DataFrame, p: np.ndarray, config: dict[str, Any]) -> dict:
    """Metrics with customer-bootstrap intervals."""
    b = config["churn"]["bootstrap"]
    return bootstrap_metrics(panel["churned"].to_numpy(int), p,
                             panel["customer_id"].to_numpy(), b["n"], b["seed"], b["level"])


def cutoff_summary(panel: pd.DataFrame, stage: str) -> pd.DataFrame:
    """Customers and churn rate per cutoff."""
    out = panel.groupby("as_of").agg(customers=("customer_id", "size"),
                                     churn_rate=("churned", "mean")).reset_index()
    out.insert(0, "stage", stage)
    out["as_of"] = out["as_of"].dt.strftime("%Y-%m-%d")
    return out


def segment_sizes(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Customers and churn rate per segment and cutoff."""
    rows = []
    for stage, panel in panels.items():
        g = panel.groupby(["as_of", "segment"]).agg(
            customers=("customer_id", "size"), churn_rate=("churned", "mean")).reset_index()
        g.insert(0, "stage", stage)
        rows.append(g)
    out = pd.concat(rows, ignore_index=True)
    out["as_of"] = out["as_of"].dt.strftime("%Y-%m-%d")
    return out


def segment_churn(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rows and churn rate per segment, pooled over the cutoffs of each stage."""
    rows = [
        panel.groupby("segment").agg(rows=("customer_id", "size"), churn_rate=("churned", "mean"))
        .reset_index().assign(stage=stage)
        for stage, panel in panels.items()
    ]
    return pd.concat(rows, ignore_index=True)[["stage", "segment", "rows", "churn_rate"]]


def feature_importance(model: Any, test: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Drop in test PR-AUC when each feature is shuffled (reporting only, no choices)."""
    result = permutation_importance(
        model, design(test, FEATURE_COLUMNS), test["churned"].astype(int),
        scoring="average_precision", n_repeats=config["churn"]["importance_repeats"],
        random_state=config["churn"]["random_state"],
    )
    out = pd.DataFrame({"feature": FEATURE_COLUMNS, "pr_auc_drop": result.importances_mean,
                        "pr_auc_drop_std": result.importances_std})
    return out.sort_values("pr_auc_drop", ascending=False, ignore_index=True)


def metrics_table(results: dict[str, dict]) -> pd.DataFrame:
    """Flat table: one row per model, value and interval per metric."""
    rows = []
    for name, by_metric in results.items():
        row = {"model": name}
        for metric, v in by_metric.items():
            row.update({metric: v["value"], f"{metric}_low": v["low"], f"{metric}_high": v["high"]})
        rows.append(row)
    return pd.DataFrame(rows)


def run_churn(tx: pd.DataFrame, config: dict[str, Any]) -> ChurnRun:
    """Build panels, compare models on validation, refit the choice, test once, save."""
    c, f = config["churn"], config["features"]
    stages = {
        "train": monthly_cutoffs(**c["train_cutoffs"]),
        "validation": monthly_cutoffs(**c["validation_cutoffs"]),
        "test": [pd.Timestamp(c["test_cutoff"])],
    }
    check_windows(stages, f["lookback_days"], f["horizon_days"],
                  tx["invoice_date"].min(), tx["invoice_date"].max())
    panels = {stage: make_panel(tx, cutoffs, config) for stage, cutoffs in stages.items()}

    # 1. Compare every candidate on validation. The test panel is not touched here.
    validation, val_pr_auc, val_p = {}, {}, {}
    for name, (cols, model) in candidate_models(config).items():
        _, val_p[name] = fit_predict(cols, model, panels["train"], panels["validation"])
        validation[name] = evaluate(panels["validation"], val_p[name], config)
        val_pr_auc[name] = validation[name]["pr_auc"]["value"]
    chosen = choose_model(val_pr_auc, c["boost_margin"])

    # 2. Refit the choice and the baselines on train + validation; score the test cutoff once.
    refit = pd.concat([panels["train"], panels["validation"]], ignore_index=True)
    check_windows({"refit": stages["train"] + stages["validation"], "test": stages["test"]},
                  f["lookback_days"], f["horizon_days"],
                  tx["invoice_date"].min(), tx["invoice_date"].max())
    models = candidate_models(config)
    test, test_p, fitted = {}, {}, {}
    for name in [*BASELINES, chosen]:
        cols, model = models[name]
        fitted[name], test_p[name] = fit_predict(cols, model, refit, panels["test"])
        test[name] = evaluate(panels["test"], test_p[name], config)
    b = c["bootstrap"]
    difference = paired_bootstrap_difference(
        panels["test"]["churned"].to_numpy(int), test_p[chosen], test_p[RECENCY],
        panels["test"]["customer_id"].to_numpy(), b["n"], b["seed"], b["level"])
    difference["comparison"] = f"{chosen} minus {RECENCY}"
    written = save_outputs(panels, stages, validation, test, chosen, val_pr_auc,
                           fitted[chosen], test_p[chosen], difference, config)
    return ChurnRun(stages, panels, chosen, val_p[chosen], test_p[chosen], fitted[chosen], written)


def save_outputs(panels, stages, validation, test, chosen, val_pr_auc,
                 final_model, final_p, difference, config) -> list[Path]:
    """Write metrics JSON, tables, calibration chart and the model."""
    reports, c = config["paths"]["reports_dir"], config["churn"]
    reports.mkdir(parents=True, exist_ok=True)
    cutoffs = pd.concat([cutoff_summary(p, s) for s, p in panels.items()], ignore_index=True)
    importance = feature_importance(final_model, panels["test"], config)
    summary = {
        "cutoffs": {s: [d.strftime("%Y-%m-%d") for d in v] for s, v in stages.items()},
        "features": FEATURE_COLUMNS,
        "selection": {
            "rule": f"{LOGISTIC} unless the best boosting model beats it on validation "
                    f"PR-AUC by {c['boost_margin']} or more",
            "validation_pr_auc": val_pr_auc,
            "chosen": chosen,
        },
        "validation": validation,
        "test": test,
        "test_pr_auc_difference": difference,
    }
    written = {
        "churn_metrics.json": None,
        "churn_cutoffs.csv": cutoffs,
        "segment_sizes.csv": segment_sizes(panels),
        "segment_churn.csv": segment_churn(panels),
        "churn_validation.csv": metrics_table(validation),
        "churn_test.csv": metrics_table(test),
        "churn_feature_importance.csv": importance,
    }
    out = []
    for name, table in written.items():
        path = reports / name
        if table is None:
            path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        else:
            table.to_csv(path, index=False, lineterminator="\n", float_format="%.6f")
        out.append(path)
    out.append(calibration_chart(panels["test"]["churned"].to_numpy(int), final_p,
                                 c["calibration_bins"],
                                 f"Calibration on test cutoff {c['test_cutoff']}: {chosen}",
                                 reports / "churn_calibration.png"))
    model_path = config["paths"]["model"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"name": chosen, "features": FEATURE_COLUMNS, "model": final_model,
                 "trained_on": summary["cutoffs"]["train"] + summary["cutoffs"]["validation"]},
                model_path)
    out.append(model_path)
    return out
