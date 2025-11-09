# backend/model/model.py
import os
import joblib
import numpy as np
import pandas as pd
import logging
from sklearn.metrics import mean_squared_error, r2_score
from data.data_loader import fetch_history_df
from model.utils import compute_sma, compute_rsi, create_sequences

try:
    from tensorflow.keras.models import load_model
    TENSORFLOW_AVAILABLE = True
except Exception:
    TENSORFLOW_AVAILABLE = False

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def load_model_and_predict(ticker, horizon=5, seq_len=30, model_dir="models", period="6mo"):
    """
    Load trained models and generate predictions.
    - Baseline: fully iterative using predicted prices to recompute SMA, RSI, MACD.
    - LSTM: standard sequence update.
    """
    scaler_path = os.path.join(model_dir, f"{ticker}_scaler.joblib")
    lr_path = os.path.join(model_dir, f"{ticker}_lr.joblib")
    feature_cols_path = os.path.join(model_dir, f"{ticker}_feature_cols.joblib")

    if not all(os.path.exists(p) for p in [scaler_path, lr_path, feature_cols_path]):
        logger.error("Missing model artifacts for %s", ticker)
        return {"error": "Models not found. Train first via /api/train"}

    scaler = joblib.load(scaler_path)
    lr = joblib.load(lr_path)
    feature_cols = joblib.load(feature_cols_path)

    df = fetch_history_df(ticker, period=period)
    if df is None or df.empty:
        logger.error("No historical data for %s", ticker)
        return {"error": "No historical data"}

    # Initial feature engineering
    df["SMA_20"] = compute_sma(df["Close"], 20)
    df["RSI_14"] = compute_rsi(df["Close"], 14)
    df["MACD"] = df["Close"].ewm(span=12, adjust=False).mean() - df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df.fillna(method="bfill", inplace=True)
    df.fillna(method="ffill", inplace=True)

    # Ensure all feature columns exist
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0

    features = df[feature_cols].values.astype(float)
    scaled_features = scaler.transform(features)
    n_features = scaled_features.shape[1]

    # Build sequences
    X_seq, y_seq = create_sequences(scaled_features, seq_len=seq_len)
    if X_seq.size == 0:
        return {"error": "Not enough data to create sequences"}

    last_seq = X_seq[-1].copy()
    recent_prices = df["Close"].values[-seq_len:].tolist()

    # --- Fully Iterative Baseline ---
    baseline_prices = []
    seq_baseline = last_seq.copy()

    for step in range(horizon):
        # Predict next scaled Close
        flat = seq_baseline.flatten().reshape(1, -1)
        p_scaled = float(np.asarray(lr.predict(flat)).reshape(-1)[0])
        p_scaled = np.clip(p_scaled, 0.0, 1.0)

        # Build scaled row for prediction
        new_row_scaled = seq_baseline[-1].copy()
        new_row_scaled[0] = p_scaled

        # Convert to actual price
        price = scaler.inverse_transform(new_row_scaled.reshape(1, n_features))[0, 0]
        recent_prices.append(price)
        if len(recent_prices) > 20:
            recent_prices.pop(0)

        # Recompute SMA, RSI, MACD features
        sma = compute_sma(pd.Series(recent_prices), 20).iloc[-1]
        rsi = compute_rsi(pd.Series(recent_prices), 14).iloc[-1]
        macd = pd.Series(recent_prices).ewm(span=12, adjust=False).mean().iloc[-1] - pd.Series(recent_prices).ewm(span=26, adjust=False).mean().iloc[-1]
        macd_signal = pd.Series(recent_prices).ewm(span=9, adjust=False).mean().iloc[-1]

        # Build new row in scaled space
        new_row = []
        for i, col in enumerate(feature_cols):
            if col == "Close":
                new_row.append(p_scaled)  # already scaled
            elif col == "SMA_20":
                # scale computed SMA
                new_row.append(scaler.transform([[sma if j == 0 else 0 for j in range(n_features)]])[0, i])
            elif col == "RSI_14":
                new_row.append(scaler.transform([[rsi if j == 0 else 0 for j in range(n_features)]])[0, i])
            elif col == "MACD":
                new_row.append(scaler.transform([[macd if j == 0 else 0 for j in range(n_features)]])[0, i])
            elif col == "MACD_signal":
                new_row.append(scaler.transform([[macd_signal if j == 0 else 0 for j in range(n_features)]])[0, i])
            else:
                # keep previous scaled value
                new_row.append(seq_baseline[-1, i])

        seq_baseline = np.concatenate([seq_baseline[1:, :], np.array(new_row).reshape(1, n_features)], axis=0)
        baseline_prices.append(price)

    # --- LSTM Predictions ---
    lstm_prices = []
    lstm_model_path = os.path.join(model_dir, f"{ticker}_lstm")
    try:
        if TENSORFLOW_AVAILABLE and os.path.exists(lstm_model_path):
            model = load_model(lstm_model_path)
            seq_l = last_seq.reshape(1, seq_len, n_features)
            for _ in range(horizon):
                p_scaled = float(model.predict(seq_l, verbose=0)[0, 0])
                p_scaled = np.clip(p_scaled, 0.0, 1.0)
                lstm_prices.append(p_scaled)
                last_other = seq_l[0, -1, 1:].reshape(1, -1)
                new_step = np.concatenate([np.array([[p_scaled]]), last_other], axis=1)
                seq_l = np.concatenate([seq_l[:, 1:, :], new_step.reshape(1, 1, n_features)], axis=1)

            seq_template_l = np.tile(last_seq[-1, :].reshape(1, n_features), (horizon, 1))
            seq_template_l[:, 0] = np.array(lstm_prices)
            lstm_prices = scaler.inverse_transform(seq_template_l)[:, 0].tolist()
    except Exception as e:
        logger.exception("LSTM prediction error: %s", e)
        lstm_prices = []

    # --- Dates ---
    last_date_obj = pd.to_datetime(df["Date"].iloc[-1]).date()
    pred_dates = [(last_date_obj + pd.Timedelta(days=i + 1)).isoformat() for i in range(horizon)]

    # --- Metrics ---
    actual_prices = df["Close"].values[-horizon:]
    if len(actual_prices) < horizon:
        actual_prices = np.pad(actual_prices, (horizon - len(actual_prices), 0), 'edge')

    def compute_metrics(y_true, y_pred):
        try:
            mse = mean_squared_error(y_true, y_pred)
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(y_true, y_pred))
            return mse, rmse, r2
        except:
            return None, None, None

    baseline_mse, baseline_rmse, baseline_r2 = compute_metrics(actual_prices, baseline_prices)
    lstm_mse, lstm_rmse, lstm_r2 = compute_metrics(actual_prices, lstm_prices)

    return {
        "baseline": baseline_prices,
        "lstm": lstm_prices,
        "dates": pred_dates,
        "metrics": {
            "baseline_mse": baseline_mse,
            "baseline_rmse": baseline_rmse,
            "baseline_r2": baseline_r2,
            "lstm_mse": lstm_mse,
            "lstm_rmse": lstm_rmse,
            "lstm_r2": lstm_r2
        }
    }
