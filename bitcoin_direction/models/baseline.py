from __future__ import annotations

import pandas as pd


def buy_and_hold_predictions(index: pd.Index) -> pd.Series:
    return pd.Series(1, index=index, name="buy_and_hold_prediction", dtype=int)
