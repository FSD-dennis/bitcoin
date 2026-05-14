from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from bitcoin_direction.config import BTC_SYMBOL, END_DATE, ProjectPaths, START_DATE
from bitcoin_direction.data.sample_data import build_sample_history

LOGGER = logging.getLogger(__name__)
EXPECTED_CACHE_END_DATE = pd.Timestamp("2025-12-31")


def load_price_history(
    paths: ProjectPaths,
    *,
    use_sample: bool,
    refresh_cache: bool,
    seed: int,
) -> pd.DataFrame:
    if use_sample:
        LOGGER.info("Using synthetic sample data instead of Yahoo Finance.")
        return _clean_history(build_sample_history(seed))

    if not refresh_cache:
        cached = _load_cache(paths.cache_file)
        if cached is not None and _covers_requested_range(cached):
            LOGGER.info("Loaded cached Bitcoin data from %s.", paths.cache_file)
            return cached

    downloaded = _download_from_yahoo()
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded.to_csv(paths.cache_file, index=False)
    LOGGER.info("Saved Bitcoin data cache to %s.", paths.cache_file)
    return downloaded


def _load_cache(cache_file: pd.PathLike[str] | str) -> pd.DataFrame | None:
    cache_path = Path(cache_file)
    if not cache_path.exists():
        return None

    cached = pd.read_csv(cache_path, parse_dates=["Date"])
    if cached.empty:
        return None

    return _clean_history(cached)


def _covers_requested_range(history: pd.DataFrame) -> bool:
    min_date = history["Date"].min().normalize()
    max_date = history["Date"].max().normalize()
    return min_date <= pd.Timestamp(START_DATE) and max_date >= EXPECTED_CACHE_END_DATE


def _download_from_yahoo() -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "yfinance is required for live downloads. Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    history = yf.download(
        BTC_SYMBOL,
        start=START_DATE,
        end=END_DATE,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if history.empty:
        raise RuntimeError("Yahoo Finance returned no Bitcoin rows for the requested date range.")

    history = history.reset_index()
    if isinstance(history.columns, pd.MultiIndex):
        history.columns = [column[0] if column[0] else column[1] for column in history.columns]

    if "Date" not in history.columns:
        history = history.rename(columns={history.columns[0]: "Date"})

    selected_columns = [
        column
        for column in ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]
        if column in history.columns
    ]
    history = history[selected_columns].copy()
    return _clean_history(history)


def _clean_history(history: pd.DataFrame) -> pd.DataFrame:
    cleaned = history.copy()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce").dt.tz_localize(None)
    cleaned = cleaned.dropna(subset=["Date"]).sort_values("Date").drop_duplicates(subset=["Date"])

    numeric_columns = [column for column in cleaned.columns if column != "Date"]
    cleaned[numeric_columns] = cleaned[numeric_columns].apply(pd.to_numeric, errors="coerce")
    cleaned[numeric_columns] = cleaned[numeric_columns].ffill()

    if "Adj Close" not in cleaned.columns:
        cleaned["Adj Close"] = cleaned["Close"]

    cleaned = cleaned.dropna(subset=["Close"]).reset_index(drop=True)
    return cleaned
