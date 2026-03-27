# src/data/collector.py — Yahoo Finance OHLCV data collector

import yfinance as yf
import pandas as pd
import logging
from datetime import datetime
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)


def fetch_ohlcv(ticker: str, start: str = None, end: str = None) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance."""
    start = start or config.START_DATE
    end = end or datetime.today().strftime('%Y-%m-%d')

    logger.info(f"Fetching {ticker} from {start} to {end}")
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for ticker: {ticker}")

    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)
    df.dropna(inplace=True)

    logger.info(f"Fetched {len(df)} rows for {ticker}")
    return df


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and validate OHLCV data."""
    original_len = len(df)

    # Remove rows where OHLCV values are non-positive
    df = df[(df['Open'] > 0) & (df['High'] > 0) &
            (df['Low'] > 0) & (df['Close'] > 0) & (df['Volume'] > 0)]

    # Fix OHLC consistency
    df = df[df['High'] >= df['Low']]
    df = df[df['High'] >= df['Open']]
    df = df[df['High'] >= df['Close']]
    df = df[df['Low'] <= df['Open']]
    df = df[df['Low'] <= df['Close']]

    # Remove duplicate indices
    df = df[~df.index.duplicated(keep='first')]

    # Forward-fill small gaps (missing trading days)
    df = df.asfreq('B', method='ffill').dropna()

    cleaned_len = len(df)
    logger.info(f"Cleaned data: {original_len} → {cleaned_len} rows "
                f"({original_len - cleaned_len} removed)")
    return df


def get_stock_data(ticker: str, start: str = None, end: str = None) -> pd.DataFrame:
    """Full pipeline: fetch + clean."""
    df = fetch_ohlcv(ticker, start, end)
    df = clean_ohlcv(df)
    return df


if __name__ == "__main__":
    df = get_stock_data("AAPL")
    print(df.tail())
    print(df.dtypes)
