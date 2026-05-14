from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from bitcoin_direction.config import DEFAULT_SEED, DEFAULT_TRAIN_END_DATE, FEATURE_COLUMNS, TARGET_COLUMN


@dataclass(frozen=True)
class SplitData:
    train: pd.DataFrame
    test: pd.DataFrame


@dataclass(frozen=True)
class ModelArtifacts:
    model: Pipeline
    split: SplitData
    predictions: pd.Series
    probabilities: pd.Series
    feature_importance: pd.Series


def split_chronologically(
    feature_frame: pd.DataFrame,
    *,
    train_end_date: str = DEFAULT_TRAIN_END_DATE,
) -> SplitData:
    cutoff = pd.Timestamp(train_end_date)
    train = feature_frame.loc[feature_frame["Date"] <= cutoff].copy()
    test = feature_frame.loc[feature_frame["Date"] > cutoff].copy()

    if train.empty or test.empty:
        raise ValueError(
            "Chronological split produced an empty train or test set. Adjust the train_end_date or input data range."
        )

    return SplitData(train=train, test=test)


def build_random_forest(random_seed: int = DEFAULT_SEED) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=5,
                    random_state=random_seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_random_forest(
    feature_frame: pd.DataFrame,
    *,
    train_end_date: str = DEFAULT_TRAIN_END_DATE,
    random_seed: int = DEFAULT_SEED,
) -> ModelArtifacts:
    split = split_chronologically(feature_frame, train_end_date=train_end_date)
    model = build_random_forest(random_seed=random_seed)

    x_train = split.train[FEATURE_COLUMNS]
    y_train = split.train[TARGET_COLUMN]
    x_test = split.test[FEATURE_COLUMNS]

    model.fit(x_train, y_train)

    predictions = pd.Series(
        model.predict(x_test),
        index=split.test.index,
        name="random_forest_prediction",
        dtype=int,
    )
    probabilities = pd.Series(
        model.predict_proba(x_test)[:, 1],
        index=split.test.index,
        name="random_forest_probability",
        dtype=float,
    )

    fitted_model = model.named_steps["model"]
    feature_importance = pd.Series(
        fitted_model.feature_importances_,
        index=FEATURE_COLUMNS,
        name="importance",
        dtype=float,
    ).sort_values(ascending=False)

    return ModelArtifacts(
        model=model,
        split=split,
        predictions=predictions,
        probabilities=probabilities,
        feature_importance=feature_importance,
    )
