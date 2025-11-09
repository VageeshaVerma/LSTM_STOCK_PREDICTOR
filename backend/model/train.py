# backend/model/train.py
import os
import joblib
import numpy as np
import logging
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from data.data_loader import fetch_history_df
from model.utils import create_sequences, scale_features, add_technical_indicators

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def train_baseline_and_lstm(ticker, period="2y", seq_len=30, save_dir="models", epochs=50, batch_size=32):
    os.makedirs(save_dir, exist_ok=True)
    df = fetch_history_df(ticker, period=period)
    if df is None or df.empty:
        return {"status": "error", "message": f"Could not fetch data for {ticker} with period {period}"}

    # Add technical indicators
    df = add_technical_indicators(df)

    # Features to use for training (baseline + LSTM)
    feature_cols = ["Close", "SMA_20", "RSI_14", "MACD", "MACD_signal", "MACD_hist", "Return", "LogReturn"]
    if "Volume_SMA_20" in df.columns:
        feature_cols += ["Volume_SMA_20", "Volume_EMA_12"]
    joblib.dump(feature_cols, os.path.join(save_dir, f"{ticker}_feature_cols.joblib"))

    # Scale features
    scaled_features, scaler = scale_features(df, feature_cols)
    joblib.dump(scaler, os.path.join(save_dir, f"{ticker}_scaler.joblib"))

    # Create sequences
    X, y = create_sequences(scaled_features, seq_len=seq_len)
    if X.size == 0:
        return {"status": "error", "message": "Not enough data for sequences"}

    # Train/test split
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    n_features = X_train.shape[2]

    # --- Baseline Linear Regression ---
    X_train_flat = X_train.reshape((X_train.shape[0], -1))
    X_test_flat = X_test.reshape((X_test.shape[0], -1))
    lr = LinearRegression()
    lr.fit(X_train_flat, y_train)
    y_pred_lr = lr.predict(X_test_flat)

    mse_lr = float(mean_squared_error(y_test, y_pred_lr))
    rmse_lr = float(np.sqrt(mse_lr))
    r2_lr = float(r2_score(y_test, y_pred_lr))

    joblib.dump(lr, os.path.join(save_dir, f"{ticker}_lr.joblib"))

    result = {
        "status": "trained_baseline",
        "ticker": ticker,
        "period": period,
        "baseline_mse": mse_lr,
        "baseline_rmse": rmse_lr,
        "baseline_r2": r2_lr,
        "examples_trained": int(len(X_train))
    }

    # --- LSTM Training ---
    if TENSORFLOW_AVAILABLE:
        from model.lstm import train_lstm_model
        lstm_res = train_lstm_model(df, feature_cols, seq_len=seq_len, save_dir=save_dir, ticker=ticker, epochs=epochs, batch_size=batch_size)
        if lstm_res["status"] == "trained_lstm":
            result.update({
                "status": "trained_baseline_and_lstm",
                "lstm_mse": lstm_res["mse"],
                "lstm_rmse": np.sqrt(lstm_res["mse"]),
                "lstm_model_path": lstm_res["model_path"],
                "examples_trained_lstm": lstm_res["examples_trained"]
            })
        else:
            result.update({"lstm_available": False})
    else:
        result.update({"lstm_available": False})

    return result
