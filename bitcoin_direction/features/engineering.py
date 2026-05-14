from __future__ import annotations

import numpy as np
import pandas as pd

from bitcoin_direction.config import FEATURE_COLUMNS, FORWARD_RETURN_COLUMN, TARGET_COLUMN


def build_feature_frame(price_history: pd.DataFrame) -> pd.DataFrame:
    features = price_history.copy()

    features["daily_return"] = features["Close"].pct_change()
    features["return_7d"] = features["Close"].pct_change(periods=7)
    features["return_30d"] = features["Close"].pct_change(periods=30)
    features["volatility_30d"] = features["daily_return"].rolling(window=30, min_periods=30).std()
    features["rsi_14"] = _compute_rsi(features["Close"], window=14)
    features[FORWARD_RETURN_COLUMN] = features["Close"].shift(-1).div(features["Close"]).sub(1.0)

    next_close = features["Close"].shift(-1)
    has_next_day = next_close.notna()
    features[TARGET_COLUMN] = np.where(has_next_day, (next_close > features["Close"]).astype(int), np.nan)

    required_columns = FEATURE_COLUMNS + [FORWARD_RETURN_COLUMN, TARGET_COLUMN]
    model_ready = features.dropna(subset=required_columns).copy()
    model_ready[TARGET_COLUMN] = model_ready[TARGET_COLUMN].astype(int)
    return model_ready.reset_index(drop=True)


def _compute_rsi(close: pd.Series, *, window: int) -> pd.Series:
    delta = close.diff()
    gains = delta.clip(lower=0.0)
    losses = -delta.clip(upper=0.0)

    average_gain = gains.rolling(window=window, min_periods=window).mean()
    average_loss = losses.rolling(window=window, min_periods=window).mean()

    relative_strength = average_gain / average_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + relative_strength))

    flat_days = (average_gain == 0.0) & (average_loss == 0.0)
    rsi = rsi.where(~(average_loss == 0.0), 100.0)
    rsi = rsi.where(~(average_gain == 0.0), 0.0)
    rsi = rsi.where(~flat_days, 50.0)
    return rsi
