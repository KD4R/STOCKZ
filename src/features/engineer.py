# src/features/engineer.py — Technical indicator feature engineering

import pandas as pd
import numpy as np
import logging
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
import config

logger = logging.getLogger(__name__)


# ─── Trend Indicators ───────────────────────────────────────────────────────

def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    for period in config.SMA_PERIODS:
        df[f'SMA_{period}'] = df['Close'].rolling(period).mean()
        df[f'SMA_{period}_dist'] = (df['Close'] - df[f'SMA_{period}']) / df[f'SMA_{period}']

    for period in config.EMA_PERIODS:
        df[f'EMA_{period}'] = df['Close'].ewm(span=period, adjust=False).mean()
        df[f'EMA_{period}_dist'] = (df['Close'] - df[f'EMA_{period}']) / df[f'EMA_{period}']

    # Golden/death cross signal
    if 'SMA_50' in df.columns and 'SMA_200' in df.columns:
        df['golden_cross'] = (df['SMA_50'] > df['SMA_200']).astype(int)

    return df


def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    fast = config.MACD_FAST
    slow = config.MACD_SLOW
    signal = config.MACD_SIGNAL

    ema_fast = df['Close'].ewm(span=fast, adjust=False).mean()
    ema_slow = df['Close'].ewm(span=slow, adjust=False).mean()
    df['MACD'] = ema_fast - ema_slow
    df['MACD_signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
    df['MACD_hist'] = df['MACD'] - df['MACD_signal']
    df['MACD_cross'] = (df['MACD'] > df['MACD_signal']).astype(int)
    return df


# ─── Momentum Indicators ─────────────────────────────────────────────────────

def add_rsi(df: pd.DataFrame) -> pd.DataFrame:
    period = config.RSI_PERIOD
    delta = df['Close'].diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = -delta.clip(upper=0).rolling(period).mean()
    rs = gain / loss.replace(0, np.nan)
    df['RSI'] = 100 - (100 / (1 + rs))
    df['RSI_overbought'] = (df['RSI'] > 70).astype(int)
    df['RSI_oversold'] = (df['RSI'] < 30).astype(int)
    return df


def add_stochastic(df: pd.DataFrame, k_period: int = 14, d_period: int = 3) -> pd.DataFrame:
    low_min = df['Low'].rolling(k_period).min()
    high_max = df['High'].rolling(k_period).max()
    df['Stoch_K'] = 100 * (df['Close'] - low_min) / (high_max - low_min).replace(0, np.nan)
    df['Stoch_D'] = df['Stoch_K'].rolling(d_period).mean()
    return df


def add_williams_r(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    high_max = df['High'].rolling(period).max()
    low_min = df['Low'].rolling(period).min()
    df['Williams_R'] = -100 * (high_max - df['Close']) / (high_max - low_min).replace(0, np.nan)
    return df


def add_roc(df: pd.DataFrame, period: int = 12) -> pd.DataFrame:
    df['ROC'] = df['Close'].pct_change(period) * 100
    return df


# ─── Volatility Indicators ───────────────────────────────────────────────────

def add_bollinger_bands(df: pd.DataFrame) -> pd.DataFrame:
    period = config.BB_PERIOD
    std = config.BB_STD
    mid = df['Close'].rolling(period).mean()
    band = df['Close'].rolling(period).std()
    df['BB_upper'] = mid + std * band
    df['BB_lower'] = mid - std * band
    df['BB_mid'] = mid
    df['BB_width'] = (df['BB_upper'] - df['BB_lower']) / mid
    df['BB_pct'] = (df['Close'] - df['BB_lower']) / (df['BB_upper'] - df['BB_lower']).replace(0, np.nan)
    return df


def add_atr(df: pd.DataFrame) -> pd.DataFrame:
    period = config.ATR_PERIOD
    hl = df['High'] - df['Low']
    hc = (df['High'] - df['Close'].shift()).abs()
    lc = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([hl, hc, lc], axis=1).max(axis=1)
    df['ATR'] = tr.rolling(period).mean()
    df['ATR_pct'] = df['ATR'] / df['Close']
    return df


def add_historical_volatility(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    log_ret = np.log(df['Close'] / df['Close'].shift())
    df['HV_20'] = log_ret.rolling(period).std() * np.sqrt(252)
    return df


# ─── Volume Indicators ───────────────────────────────────────────────────────

def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    period = config.VOLUME_SMA_PERIOD
    df['Volume_SMA'] = df['Volume'].rolling(period).mean()
    df['Volume_ratio'] = df['Volume'] / df['Volume_SMA'].replace(0, np.nan)
    df['Volume_change'] = df['Volume'].pct_change()

    # On-Balance Volume
    obv = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()
    df['OBV'] = obv
    df['OBV_SMA'] = df['OBV'].rolling(period).mean()
    df['OBV_signal'] = (df['OBV'] > df['OBV_SMA']).astype(int)

    # Volume Price Trend
    df['VPT'] = (df['Close'].pct_change() * df['Volume']).cumsum()
    return df


# ─── Price Action Features ───────────────────────────────────────────────────

def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    df['returns_1d'] = df['Close'].pct_change(1)
    df['returns_3d'] = df['Close'].pct_change(3)
    df['returns_5d'] = df['Close'].pct_change(5)
    df['returns_10d'] = df['Close'].pct_change(10)

    # Candle body and shadow features
    df['candle_body'] = (df['Close'] - df['Open']) / df['Open']
    df['candle_upper_shadow'] = (df['High'] - df[['Close', 'Open']].max(axis=1)) / df['Open']
    df['candle_lower_shadow'] = (df[['Close', 'Open']].min(axis=1) - df['Low']) / df['Open']
    df['is_bullish'] = (df['Close'] > df['Open']).astype(int)

    # Gap
    df['gap'] = (df['Open'] - df['Close'].shift()) / df['Close'].shift()
    return df


# ─── Label Generation ────────────────────────────────────────────────────────

def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Binary label: 1 if next candle close > current candle close."""
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    return df


# ─── Master Pipeline ─────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Engineering features...")
    df = df.copy()
    df = add_moving_averages(df)
    df = add_macd(df)
    df = add_rsi(df)
    df = add_stochastic(df)
    df = add_williams_r(df)
    df = add_roc(df)
    df = add_bollinger_bands(df)
    df = add_atr(df)
    df = add_historical_volatility(df)
    df = add_volume_features(df)
    df = add_price_features(df)
    df = create_labels(df)

    # Drop rows with NaN from rolling windows + last row (no label)
    df.dropna(inplace=True)
    logger.info(f"Feature engineering complete. Shape: {df.shape}")
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return feature column names (excluding raw OHLCV + target)."""
    exclude = {'Open', 'High', 'Low', 'Close', 'Volume', 'target'}
    return [c for c in df.columns if c not in exclude]


if __name__ == "__main__":
    from src.data.collector import get_stock_data
    df = get_stock_data("AAPL")
    df = engineer_features(df)
    print(df[get_feature_columns(df)].tail())
    print(f"Features: {len(get_feature_columns(df))}")
