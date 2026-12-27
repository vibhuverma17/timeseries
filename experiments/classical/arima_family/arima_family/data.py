"""Daily closing prices from Yahoo Finance, cached in data/ so reruns use the same numbers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"


def close(ticker: str, start: str, end: str) -> pd.Series:
    """Split- and dividend-adjusted closes for [start, end)."""
    cache = DATA / f"{ticker}_{start}_{end}.csv"
    if not cache.exists():
        import yfinance as yf

        df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
        if df.empty:
            raise SystemExit(f"Yahoo Finance returned no data for {ticker}; try again in a few minutes.")
        DATA.mkdir(exist_ok=True)
        df["Close"].squeeze().rename("Close").to_csv(cache)
    return pd.read_csv(cache, index_col=0, parse_dates=True)["Close"]
