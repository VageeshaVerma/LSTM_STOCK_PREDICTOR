# backend/model/utils.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

def compute_sma(series: pd.Series, window: int = 14):
    return series.rolling(window=window).mean()

def compute_ema(series: pd.Series, span: int = 14):
    return series.ewm(span=span, adjust=False).mean()

def compute_rsi(series: pd.Series, window: int = 14):
    delta = series.diff()
    up = delta.clip(lower=0).fillna(0)
    down = -delta.clip(upper=0).fillna(0)
    ma_up = up.rolling(window).mean()
    ma_down = down.rolling(window).mean()
    rs = ma_up / (ma_down + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_macd_hist(series: pd.Series):
    macd = compute_ema(series, 12) - compute_ema(series, 26)
    signal = compute_ema(macd, 9)
    hist = macd - signal
    return macd, signal, hist

def compute_returns(series: pd.Series):
    return series.pct_change().fillna(0)

def compute_log_returns(series: pd.Series):
    return np.log(series / series.shift(1)).fillna(0)

def create_sequences(values: np.ndarray, seq_len: int = 30):
    """
    values: numpy array of shape (n_rows, n_features)
    returns X, y where:
     - X shape = (n_samples, seq_len, n_features)
     - y shape = (n_samples,)   (target is column 0 = Close)
    """
    X, y = [], []
    for i in range(len(values) - seq_len):
        X.append(values[i:i+seq_len])
        y.append(values[i+seq_len, 0])
    if len(X) == 0:
        return np.array([]), np.array([])
    return np.array(X), np.array(y)

def scale_features(df: pd.DataFrame, feature_cols: list, scaler: MinMaxScaler = None):
    """
    Fit or apply a MinMaxScaler on the feature columns and return scaled array and scaler object.
    """
    if scaler is None:
        scaler = MinMaxScaler()
        df_scaled = scaler.fit_transform(df[feature_cols].values.astype(float))
    else:
        df_scaled = scaler.transform(df[feature_cols].values.astype(float))
    return df_scaled, scaler

def add_technical_indicators(df: pd.DataFrame):
    """
    Adds extra features to improve LSTM predictions.
    """
    df["SMA_20"] = compute_sma(df["Close"], 20)
    df["RSI_14"] = compute_rsi(df["Close"], 14)
    df["MACD"], df["MACD_signal"], df["MACD_hist"] = compute_macd_hist(df["Close"])
    df["Return"] = compute_returns(df["Close"])
    df["LogReturn"] = compute_log_returns(df["Close"])
    
    if "Volume" in df.columns:
        df["Volume_SMA_20"] = compute_sma(df["Volume"], 20)
        df["Volume_EMA_12"] = compute_ema(df["Volume"], 12)

    df.fillna(method="bfill", inplace=True)
    df.fillna(method="ffill", inplace=True)
    return df
