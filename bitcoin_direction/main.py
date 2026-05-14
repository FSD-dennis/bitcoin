from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import numpy as np

from bitcoin_direction.config import DEFAULT_SEED, DEFAULT_TRAIN_END_DATE, ProjectPaths
from bitcoin_direction.data.loader import load_price_history
from bitcoin_direction.features.engineering import build_feature_frame
from bitcoin_direction.models.baseline import buy_and_hold_predictions
from bitcoin_direction.models.pipeline import train_random_forest
from bitcoin_direction.reporting.outputs import evaluate_and_save

LOGGER = logging.getLogger(__name__)


def main() -> int:
    args = _parse_args()
    _configure_logging()
    _set_reproducible_seed(args.random_seed)

    paths = ProjectPaths.from_package()
    paths.ensure_runtime_directories()

    price_history = load_price_history(
        paths,
        use_sample=args.use_sample,
        refresh_cache=args.refresh_cache,
        seed=args.random_seed,
    )
    feature_frame = build_feature_frame(price_history)
    artifacts = train_random_forest(
        feature_frame,
        train_end_date=args.train_end_date,
        random_seed=args.random_seed,
    )
    baseline_predictions = buy_and_hold_predictions(artifacts.split.test.index)
    run_label = "sample" if args.use_sample else "full"

    metrics, saved = evaluate_and_save(
        paths=paths,
        train_rows=len(artifacts.split.train.index),
        test_frame=artifacts.split.test,
        model=artifacts.model,
        model_predictions=artifacts.predictions,
        model_probabilities=artifacts.probabilities,
        baseline_predictions=baseline_predictions,
        feature_importance=artifacts.feature_importance,
        run_label=run_label,
    )

    summary = {
        "run_label": run_label,
        "train_rows": int(len(artifacts.split.train.index)),
        "test_rows": int(len(artifacts.split.test.index)),
        "random_forest_accuracy": round(metrics["random_forest"]["accuracy"], 4),
        "buy_and_hold_accuracy": round(metrics["buy_and_hold"]["accuracy"], 4),
        "random_forest_total_return": round(metrics["random_forest"]["total_return"], 4),
        "buy_and_hold_total_return": round(metrics["buy_and_hold"]["total_return"], 4),
        "outputs": {
            "metrics": _relative_to_root(saved.metrics_path, paths),
            "predictions": _relative_to_root(saved.predictions_path, paths),
            "feature_importance": _relative_to_root(saved.feature_importance_path, paths),
            "model": _relative_to_root(saved.model_path, paths),
            "cumulative_plot": _relative_to_root(saved.cumulative_plot_path, paths),
            "feature_plot": _relative_to_root(saved.feature_plot_path, paths),
        },
    }
    LOGGER.info("Run complete.\n%s", json.dumps(summary, indent=2))
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bitcoin daily direction prediction pipeline.")
    parser.add_argument(
        "--use-sample",
        action="store_true",
        help="Run the pipeline on synthetic sample data instead of Yahoo Finance data.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Ignore any cached Yahoo Finance data and download again.",
    )
    parser.add_argument(
        "--train-end-date",
        default=DEFAULT_TRAIN_END_DATE,
        help="Inclusive end date for the training split, in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=DEFAULT_SEED,
        help="Seed used for reproducible synthetic data and model training.",
    )
    return parser.parse_args()


def _configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def _set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def _relative_to_root(path_string: str, paths: ProjectPaths) -> str:
    return str(Path(path_string).resolve().relative_to(paths.root))


if __name__ == "__main__":
    raise SystemExit(main())