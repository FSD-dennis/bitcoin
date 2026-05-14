from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from bitcoin_direction.config import FORWARD_RETURN_COLUMN, ProjectPaths, TARGET_COLUMN


@dataclass(frozen=True)
class SavedArtifacts:
    metrics_path: str
    predictions_path: str
    feature_importance_path: str
    model_path: str
    cumulative_plot_path: str
    feature_plot_path: str


def evaluate_and_save(
    *,
    paths: ProjectPaths,
    train_rows: int,
    test_frame: pd.DataFrame,
    model,
    model_predictions: pd.Series,
    model_probabilities: pd.Series,
    baseline_predictions: pd.Series,
    feature_importance: pd.Series,
    run_label: str,
) -> tuple[dict[str, object], SavedArtifacts]:
    strategy_frame = _build_strategy_frame(
        test_frame=test_frame,
        model_predictions=model_predictions,
        model_probabilities=model_probabilities,
        baseline_predictions=baseline_predictions,
    )

    metrics = {
        "run_label": run_label,
        "train_rows": int(train_rows),
        "test_rows": int(len(test_frame.index)),
        "random_forest": _classification_metrics(
            y_true=strategy_frame[TARGET_COLUMN],
            y_pred=strategy_frame["random_forest_prediction"],
            score=strategy_frame["random_forest_probability"],
            total_return=strategy_frame["rf_cumulative_return"].iloc[-1],
        ),
        "buy_and_hold": _classification_metrics(
            y_true=strategy_frame[TARGET_COLUMN],
            y_pred=strategy_frame["buy_and_hold_prediction"],
            score=strategy_frame["buy_and_hold_prediction"],
            total_return=strategy_frame["buy_and_hold_cumulative_return"].iloc[-1],
        ),
    }

    saved = _save_artifacts(
        paths=paths,
        strategy_frame=strategy_frame,
        metrics=metrics,
        model=model,
        feature_importance=feature_importance,
        run_label=run_label,
    )
    return metrics, saved


def _build_strategy_frame(
    *,
    test_frame: pd.DataFrame,
    model_predictions: pd.Series,
    model_probabilities: pd.Series,
    baseline_predictions: pd.Series,
) -> pd.DataFrame:
    strategy_frame = test_frame[["Date", "Close", TARGET_COLUMN, FORWARD_RETURN_COLUMN]].copy()
    strategy_frame["random_forest_prediction"] = model_predictions.to_numpy()
    strategy_frame["random_forest_probability"] = model_probabilities.to_numpy()
    strategy_frame["buy_and_hold_prediction"] = baseline_predictions.to_numpy()

    strategy_frame["rf_strategy_return"] = strategy_frame[FORWARD_RETURN_COLUMN].where(
        strategy_frame["random_forest_prediction"].eq(1),
        0.0,
    )
    strategy_frame["buy_and_hold_return"] = strategy_frame[FORWARD_RETURN_COLUMN]
    strategy_frame["rf_cumulative_return"] = (1.0 + strategy_frame["rf_strategy_return"]).cumprod().sub(1.0)
    strategy_frame["buy_and_hold_cumulative_return"] = (
        (1.0 + strategy_frame["buy_and_hold_return"]).cumprod().sub(1.0)
    )
    return strategy_frame


def _classification_metrics(
    *,
    y_true: pd.Series,
    y_pred: pd.Series,
    score: pd.Series,
    total_return: float,
) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "total_return": float(total_return),
    }

    if y_true.nunique() > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, score))

    return metrics


def _save_artifacts(
    *,
    paths: ProjectPaths,
    strategy_frame: pd.DataFrame,
    metrics: dict[str, object],
    model,
    feature_importance: pd.Series,
    run_label: str,
) -> SavedArtifacts:
    metrics_path = paths.report_dir / f"metrics_{run_label}.json"
    predictions_path = paths.report_dir / f"predictions_{run_label}.csv"
    feature_importance_path = paths.report_dir / f"feature_importance_{run_label}.csv"
    model_path = paths.model_dir / f"random_forest_{run_label}.joblib"
    cumulative_plot_path = paths.plot_dir / f"cumulative_returns_{run_label}.png"
    feature_plot_path = paths.plot_dir / f"feature_importance_{run_label}.png"

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    strategy_frame.to_csv(predictions_path, index=False)
    feature_importance.rename_axis("feature").to_csv(feature_importance_path)
    joblib.dump(model, model_path)

    _plot_cumulative_returns(strategy_frame, cumulative_plot_path)
    _plot_feature_importance(feature_importance, feature_plot_path)

    return SavedArtifacts(
        metrics_path=str(metrics_path),
        predictions_path=str(predictions_path),
        feature_importance_path=str(feature_importance_path),
        model_path=str(model_path),
        cumulative_plot_path=str(cumulative_plot_path),
        feature_plot_path=str(feature_plot_path),
    )


def _plot_cumulative_returns(strategy_frame: pd.DataFrame, output_path) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.plot(
        strategy_frame["Date"],
        strategy_frame["rf_cumulative_return"],
        label="Random Forest",
        linewidth=2,
    )
    axis.plot(
        strategy_frame["Date"],
        strategy_frame["buy_and_hold_cumulative_return"],
        label="Buy and Hold",
        linewidth=2,
        linestyle="--",
    )
    axis.set_title("Cumulative Return Comparison")
    axis.set_xlabel("Date")
    axis.set_ylabel("Cumulative Return")
    axis.legend()
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def _plot_feature_importance(feature_importance: pd.Series, output_path) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))
    feature_importance.sort_values().plot(kind="barh", ax=axis)
    axis.set_title("Random Forest Feature Importance")
    axis.set_xlabel("Importance")
    axis.set_ylabel("Feature")
    axis.grid(axis="x", alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)
