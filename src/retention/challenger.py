"""XGBoost challenger to the logistic regression churn model.

Tuned on the first validation cutoffs, compared on the later ones. The test cutoff is
scored once afterwards as a "second look at the test period"; it never affects the choice.
"""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from retention.churn import LOGISTIC, ChurnRun, candidate_models, design, evaluate  # noqa: E402
from retention.evaluate import paired_bootstrap_difference  # noqa: E402
from retention.features import FEATURE_COLUMNS  # noqa: E402

XGBOOST = "XGBoost"
INTEGER_SETTINGS = ("max_depth", "n_estimators")
SETTINGS = ("max_depth", "learning_rate", "n_estimators", "min_child_weight", "subsample",
            "colsample_bytree", "reg_lambda")


def sample_settings(space: dict[str, list[float]], n: int, seed: int) -> list[dict[str, Any]]:
    """Random search settings. Learning rate and reg_lambda are drawn on a log scale."""
    rng = np.random.default_rng(seed)
    settings = []
    for _ in range(n):
        settings.append({
            "max_depth": int(rng.integers(space["max_depth"][0], space["max_depth"][1] + 1)),
            "learning_rate": float(np.exp(rng.uniform(*np.log(space["learning_rate"])))),
            "n_estimators": int(rng.integers(space["n_estimators"][0],
                                             space["n_estimators"][1] + 1)),
            "min_child_weight": float(rng.uniform(*space["min_child_weight"])),
            "subsample": float(rng.uniform(*space["subsample"])),
            "colsample_bytree": float(rng.uniform(*space["colsample_bytree"])),
            "reg_lambda": float(np.exp(rng.uniform(*np.log(space["reg_lambda"])))),
        })
    return settings


def xgb_model(setting: dict[str, Any], seed: int) -> XGBClassifier:
    """XGBoost classifier with no class weights."""
    return XGBClassifier(**setting, tree_method="hist", random_state=seed, n_jobs=4,
                         eval_metric="logloss")


def fit(model: Any, panel: pd.DataFrame) -> Any:
    """Fit on all features."""
    return model.fit(design(panel, FEATURE_COLUMNS), panel["churned"].astype(int))


def predict(model: Any, panel: pd.DataFrame) -> np.ndarray:
    """Churn probability."""
    return model.predict_proba(design(panel, FEATURE_COLUMNS))[:, 1]


def pr_auc(model: Any, panel: pd.DataFrame) -> float:
    """PR-AUC on a panel."""
    return float(average_precision_score(panel["churned"].astype(int), predict(model, panel)))


def split_validation(panel: pd.DataFrame, tune: list[str], compare: list[str]
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tuning and comparison panels; tuning cutoffs must all come before comparison ones."""
    tune_ts, compare_ts = pd.to_datetime(tune), pd.to_datetime(compare)
    if tune_ts.max() >= compare_ts.min():
        raise AssertionError("Tuning cutoffs must come before comparison cutoffs")
    if not set(tune_ts) | set(compare_ts) <= set(panel["as_of"]):
        raise AssertionError("Tuning and comparison cutoffs must be validation cutoffs")
    return panel[panel["as_of"].isin(tune_ts)], panel[panel["as_of"].isin(compare_ts)]


def shap_summary(model: XGBClassifier, panel: pd.DataFrame, path: Path) -> Path:
    """SHAP summary (beeswarm) chart on the comparison cutoffs."""
    import shap

    X = design(panel, FEATURE_COLUMNS)
    values = shap.TreeExplainer(model).shap_values(X)
    shap.summary_plot(values, X, show=False, max_display=len(FEATURE_COLUMNS))
    fig = plt.gcf()
    fig.suptitle("XGBoost challenger: SHAP values, validation cutoffs 2011-05 and 2011-06")
    fig.tight_layout()
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)
    return path


def run_challenger(churn: ChurnRun, config: dict[str, Any]) -> list[Path]:
    """Random search, comparison with logistic regression, one look at the test period."""
    x, b = config["xgboost"], config["churn"]["bootstrap"]
    train, test = churn.panels["train"], churn.panels["test"]
    tune, compare = split_validation(churn.panels["validation"], x["tune_cutoffs"],
                                     x["compare_cutoffs"])

    search = []
    for i, setting in enumerate(sample_settings(x["space"], x["n_settings"], x["seed"]), 1):
        model = fit(xgb_model(setting, x["seed"]), train)
        search.append({"setting": i, **setting, "train_pr_auc": pr_auc(model, train),
                       "tune_pr_auc": pr_auc(model, tune)})
    search = pd.DataFrame(search).sort_values(["tune_pr_auc", "setting"], ascending=[False, True])
    top = search.iloc[0]
    best = {k: int(top[k]) if k in INTEGER_SETTINGS else float(top[k]) for k in SETTINGS}

    xgb = fit(xgb_model(best, x["seed"]), train)
    logistic = fit(candidate_models(config)[LOGISTIC][1], train)
    overfit = pd.DataFrame([
        {"model": name, "train_pr_auc": pr_auc(m, train), "tune_pr_auc": pr_auc(m, tune),
         "compare_pr_auc": pr_auc(m, compare)}
        for name, m in ((LOGISTIC, logistic), (XGBOOST, xgb))
    ])
    p_xgb, p_lr = predict(xgb, compare), predict(logistic, compare)
    difference = paired_bootstrap_difference(compare["churned"].to_numpy(int), p_xgb, p_lr,
                                             compare["customer_id"].to_numpy(), b["n"],
                                             b["seed"], b["level"])
    chosen = XGBOOST if difference["value"] >= x["margin"] else LOGISTIC

    # Second look at the test period: refit on train + validation, score once, report only.
    refit = pd.concat([train, churn.panels["validation"]], ignore_index=True)
    xgb_refit = fit(xgb_model(best, x["seed"]), refit)
    p_test = predict(xgb_refit, test)
    second_look = {
        XGBOOST: evaluate(test, p_test, config),
        f"{XGBOOST} minus {churn.chosen}": paired_bootstrap_difference(
            test["churned"].to_numpy(int), p_test, churn.test_p,
            test["customer_id"].to_numpy(), b["n"], b["seed"], b["level"]),
    }

    reports = config["paths"]["reports_dir"]
    summary = {
        "best_setting": best,
        "rule": f"use {XGBOOST} only if it beats {LOGISTIC} on comparison-cutoff PR-AUC by "
                f"{x['margin']} or more",
        "comparison_cutoffs": x["compare_cutoffs"], "tuning_cutoffs": x["tune_cutoffs"],
        "comparison_pr_auc_difference_xgb_minus_logistic": difference,
        "chosen": chosen, "challenger_only": chosen != XGBOOST,
        "second_look_at_the_test_period": second_look,
        "second_look_note": "scored after the choice was fixed; reporting only",
    }
    written = [reports / "xgb_comparison.json", reports / "xgb_search.csv",
               reports / "xgb_overfitting.csv"]
    written[0].write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    search.to_csv(written[1], index=False, lineterminator="\n", float_format="%.6f")
    overfit.to_csv(written[2], index=False, lineterminator="\n", float_format="%.6f")
    written.append(shap_summary(xgb, compare, reports / "xgb_shap_summary.png"))
    if chosen == XGBOOST:
        raise NotImplementedError(
            "XGBoost won: switch the target list, its backtest and EXPERIMENT.md to it")
    return written
