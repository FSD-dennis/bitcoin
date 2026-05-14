from __future__ import annotations

import numpy as np
import pandas as pd


def build_sample_history(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2016-01-01", "2025-12-31", freq="D")

    shocks = rng.normal(loc=0.00145, scale=0.028, size=len(dates))
    close = 430.0 * np.exp(np.cumsum(shocks))

    open_price = close * (1.0 + rng.normal(loc=0.0, scale=0.004, size=len(dates)))
    high = np.maximum(open_price, close) * (1.0 + rng.uniform(0.0, 0.012, size=len(dates)))
    low = np.minimum(open_price, close) * (1.0 - rng.uniform(0.0, 0.012, size=len(dates)))
    volume = rng.integers(500_000_000, 20_000_000_000, size=len(dates))

    sample = pd.DataFrame(
        {
            "Date": dates,
            "Open": open_price,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close,
            "Volume": volume,
        }
    )
    return sample.round(2)
