"""Data loading for financial econometrics analysis."""

import logging
import numpy as np
import pandas as pd
import yfinance as yf

from config import DATA_START

logger = logging.getLogger(__name__)


def fetch_prices(tickers: list[str], start: str = DATA_START) -> pd.DataFrame:
    """Fetch adjusted close prices for multiple tickers."""
    data = yf.download(tickers, start=start, auto_adjust=True, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"]
    else:
        prices = data[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices.dropna(how="all").ffill()
    logger.info(f"Loaded {len(prices)} days for {list(prices.columns)}")
    return prices


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Log returns."""
    return np.log(prices / prices.shift(1)).dropna()


def fetch_pair_prices(ticker1: str, ticker2: str, start: str = DATA_START) -> pd.DataFrame:
    """Fetch prices for a pair, aligned on dates."""
    prices = fetch_prices([ticker1, ticker2], start)
    prices = prices.dropna()
    return prices
