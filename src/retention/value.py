"""90-day value: spend if the customer buys, combined with churn probability.

This is a 90-day value, not a lifetime value.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, StandardScaler  # noqa: E402

from retention.churn import ChurnRun, design  # noqa: E402
from retention.features import FEATURE_COLUMNS  # noqa: E402

LAST_90 = "Baseline: last 90 days spend"
HALF_180 = "Baseline: 180-day spend / 2"
RIDGE = "Ridge on log spend x (1 - churn)"
POISSON = "Boosting (Poisson) x (1 - churn)"
SIMPLEST_FIRST = [LAST_90, HALF_180, RIDGE, POISSON]
BASELINE_COLUMNS = {LAST_90: "spend_recent", HALF_180: "net_spend"}
BASELINE_FACTOR = {LAST_90: 1.0, HALF_180: 0.5}


class LogRidge:
    """Ridge regression on log1p(spend), back-transformed with Duan's smearing factor."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LogRidge":
        """Fit on log1p(y) and store the mean of exp(residuals)."""
        self.model = make_pipeline(FunctionTransformer(np.log1p), StandardScaler(), Ridge())
        target = np.log1p(y)
        self.model.fit(X, target)
        self.smearing = float(np.mean(np.exp(target - self.model.predict(X))))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Expected spend in pounds, floored at 0."""
        return np.clip(self.smearing * np.exp(self.model.predict(X)) - 1, 0, None)


def spend_models(config: dict[str, Any]) -> dict[str, Any]:
    """Models of spend if the customer buys. Default settings only."""
    return {
        RIDGE: LogRidge(),
        POISSON: HistGradientBoostingRegressor(
            loss="poisson", random_state=config["churn"]["random_state"]),
    }


def fit_spend(model: Any, panel: pd.DataFrame) -> Any:
    """Fit on customers who bought in the 90 days (target: spend_90d)."""
    buyers = panel[~panel["churned"]]
    return model.fit(design(buyers, FEATURE_COLUMNS), buyers["spend_90d"].to_numpy(float))


def spend_if_buy(name: str, model: Any, panel: pd.DataFrame) -> np.ndarray:
    """Predicted spend if the customer buys. For a baseline, its own value is used."""
    if name in BASELINE_COLUMNS:
        return panel[BASELINE_COLUMNS[name]].to_numpy(float) * BASELINE_FACTOR[name]
    return model.predict(design(panel, FEATURE_COLUMNS))


def expected_spend(name: str, conditional: np.ndarray, churn_p: np.ndarray) -> np.ndarray:
    """Baselines are used as they are; models are multiplied by (1 - churn probability)."""
    return conditional if name in BASELINE_COLUMNS else (1 - churn_p) * conditional


def capped_mae(actual: np.ndarray, predicted: np.ndarray, cap: float) -> float:
    """Mean absolute error with both sides capped, so a few huge buyers do not dominate."""
    return float(np.mean(np.abs(np.minimum(actual, cap) - np.minimum(predicted, cap))))


def choose_value_model(mae: dict[str, float], tolerance: float) -> str:
    """Simplest option whose MAE is within `tolerance` of the best."""
    best = min(mae.values())
    return next(n for n in SIMPLEST_FIRST if n in mae and mae[n] <= best * (1 + tolerance))


def report_rows(panel: pd.DataFrame, predicted: np.ndarray, cap: float, name: str) -> list[dict]:
    """MAE and totals for all customers and for customers who are not bulk buyers."""
    rows = []
    for subset, mask in (("All customers", np.ones(len(panel), bool)),
                         ("Excluding bulk buyers", ~panel["is_bulk_buyer"].to_numpy(bool))):
        actual = panel["spend_90d"].to_numpy(float)[mask]
        rows.append({"model": name, "customers": subset, "rows": int(mask.sum()),
                     "mae_capped": capped_mae(actual, predicted[mask], cap),
                     "total_predicted": float(predicted[mask].sum()),
                     "total_actual": float(actual.sum())})
    return rows


def decile_table(panel: pd.DataFrame, predicted: np.ndarray, bins: int) -> pd.DataFrame:
    """Mean predicted and actual 90-day value by decile of prediction (1 = lowest)."""
    out = pd.DataFrame({"predicted": predicted, "actual": panel["spend_90d"].to_numpy(float),
                        "bulk": panel["is_bulk_buyer"].to_numpy(bool)})
    frames = []
    for subset, data in (("All customers", out), ("Excluding bulk buyers", out[~out["bulk"]])):
        decile = pd.qcut(data["predicted"].rank(method="first"), bins, labels=False) + 1
        g = data.groupby(decile)[["predicted", "actual"]].mean().reset_index(names="decile")
        frames.append(g.assign(customers=subset))
    return pd.concat(frames, ignore_index=True)


def decile_chart(deciles: pd.DataFrame, title: str, path: Path) -> Path:
    """Bar chart of mean predicted vs actual 90-day value per decile."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, (subset, d) in zip(axes, deciles.groupby("customers"), strict=True):
        x = d["decile"].to_numpy()
        ax.bar(x - 0.2, d["predicted"], width=0.4, label="Predicted")
        ax.bar(x + 0.2, d["actual"], width=0.4, label="Actual")
        ax.set(title=subset, xlabel="Decile of predicted 90-day value",
               ylabel="Mean 90-day value (£)", xticks=x)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)
    return path


@dataclass
class ValueRun:
    """The chosen 90-day value option and its spend-if-buy predictions."""

    chosen: str
    model: Any
    validation_spend_if_buy: np.ndarray
    test_spend_if_buy: np.ndarray
    written: list[Path] = field(default_factory=list)


def run_value(churn: ChurnRun, config: dict[str, Any]) -> ValueRun:
    """Compare options on validation, refit the choice, test once on the test cutoff."""
    v, panels = config["value"], churn.panels
    train, val, test = panels["train"], panels["validation"], panels["test"]
    cap = float(np.quantile(train["spend_90d"], v["cap_quantile"]))

    validation_rows, val_mae, val_conditional = [], {}, {}
    models = spend_models(config)
    for name in SIMPLEST_FIRST:
        model = fit_spend(models[name], train) if name in models else None
        val_conditional[name] = spend_if_buy(name, model, val)
        predicted = expected_spend(name, val_conditional[name], churn.validation_p)
        validation_rows += report_rows(val, predicted, cap, name)
        val_mae[name] = capped_mae(val["spend_90d"].to_numpy(float), predicted, cap)
    chosen = choose_value_model(val_mae, v["simpler_tolerance"])

    # Refit on train + validation and score the test cutoff once. Baselines need no fit.
    refit = pd.concat([train, val], ignore_index=True)
    test_rows, test_conditional, final = [], {}, {}
    models = spend_models(config)
    for name in dict.fromkeys([LAST_90, HALF_180, chosen]):
        final[name] = fit_spend(models[name], refit) if name in models else None
        test_conditional[name] = spend_if_buy(name, final[name], test)
        predicted = expected_spend(name, test_conditional[name], churn.test_p)
        test_rows += report_rows(test, predicted, cap, name)
    test_expected = expected_spend(chosen, test_conditional[chosen], churn.test_p)

    reports = config["paths"]["reports_dir"]
    deciles = decile_table(test, test_expected, v["deciles"])
    summary = {
        "name": "90-day value (not lifetime value)",
        "cap_pounds": cap,
        "selection": {"rule": f"lowest capped validation MAE; simplest option within "
                              f"{v['simpler_tolerance']:.0%} of the best is preferred",
                      "order_simplest_first": SIMPLEST_FIRST,
                      "validation_mae_capped": val_mae, "chosen": chosen,
                      "baseline_chosen": chosen in BASELINE_COLUMNS},
    }
    written = [reports / "value_metrics.json", reports / "value_validation.csv",
               reports / "value_test.csv", reports / "value_deciles.csv"]
    written[0].write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for path, table in zip(written[1:], (pd.DataFrame(validation_rows), pd.DataFrame(test_rows),
                                         deciles), strict=True):
        table.to_csv(path, index=False, lineterminator="\n", float_format="%.6f")
    written.append(decile_chart(deciles, f"Test cutoff {config['churn']['test_cutoff']}: "
                                         f"90-day value, {chosen}", reports / "value_deciles.png"))
    return ValueRun(chosen, final[chosen], val_conditional[chosen], test_conditional[chosen],
                    written)
