"""Metrics with customer-bootstrap intervals, and the calibration chart."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402

METRICS = ["pr_auc", "roc_auc", "brier", "mean_predicted", "actual_churn"]


def metrics(y: np.ndarray, p: np.ndarray, weight: np.ndarray | None = None) -> dict[str, float]:
    """PR-AUC, ROC-AUC, Brier score, mean predicted churn and actual churn rate."""
    return {
        "pr_auc": float(average_precision_score(y, p, sample_weight=weight)),
        "roc_auc": float(roc_auc_score(y, p, sample_weight=weight)),
        "brier": float(brier_score_loss(y, p, sample_weight=weight)),
        "mean_predicted": float(np.average(p, weights=weight)),
        "actual_churn": float(np.average(y, weights=weight)),
    }


def bootstrap_metrics(
    y: np.ndarray, p: np.ndarray, customers: np.ndarray, n: int, seed: int, level: float
) -> dict[str, dict[str, float]]:
    """Point estimate and interval for each metric, resampling customers with replacement.

    A customer seen at several cutoffs is drawn with all their rows, so the interval
    reflects that rows of one customer are not independent.
    """
    codes, uniques = pd.factorize(customers)
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in METRICS}
    for _ in range(n):
        counts = np.bincount(rng.integers(0, len(uniques), len(uniques)), minlength=len(uniques))
        for name, value in metrics(y, p, counts[codes].astype(float)).items():
            draws[name].append(value)
    tail = (1 - level) / 2 * 100
    point = metrics(y, p)
    return {
        name: {
            "value": point[name],
            "low": float(np.percentile(draws[name], tail)),
            "high": float(np.percentile(draws[name], 100 - tail)),
        }
        for name in METRICS
    }


def paired_bootstrap_difference(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, customers: np.ndarray,
    n: int, seed: int, level: float,
) -> dict[str, float]:
    """PR-AUC of model A minus model B, with both scored on the same customer resamples."""
    codes, uniques = pd.factorize(customers)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(uniques), len(uniques)),
                        minlength=len(uniques))[codes].astype(float)
        draws.append(average_precision_score(y, p_a, sample_weight=w)
                     - average_precision_score(y, p_b, sample_weight=w))
    tail = (1 - level) / 2 * 100
    return {
        "value": float(average_precision_score(y, p_a) - average_precision_score(y, p_b)),
        "low": float(np.percentile(draws, tail)),
        "high": float(np.percentile(draws, 100 - tail)),
    }


def calibration_chart(y: np.ndarray, p: np.ndarray, bins: int, title: str, path: Path) -> Path:
    """Save predicted vs actual churn by equal-sized bins of predicted probability."""
    actual, predicted = calibration_curve(y, p, n_bins=bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Perfect calibration")
    ax.plot(predicted, actual, marker="o", label="Model")
    ax.set(xlabel="Mean predicted churn", ylabel="Actual churn rate", title=title,
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)
    return path
