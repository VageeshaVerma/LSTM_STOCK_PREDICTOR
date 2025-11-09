# backend/model/lstm.py
import os
import joblib
import numpy as np
import logging
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.callbacks import EarlyStopping
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def train_lstm_model(df, feature_cols, seq_len=30, save_dir="models", ticker="AAPL", epochs=100, batch_size=32):
    os.makedirs(save_dir, exist_ok=True)
    model_dir = os.path.join(save_dir, f"{ticker}_lstm")

    if not TENSORFLOW_AVAILABLE:
        return {"status": "tensorflow_not_available", "mse": None, "model_path": None}

    X_all = df[feature_cols].values.astype(float)

    scaler_path = os.path.join(save_dir, f"{ticker}_scaler.joblib")
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        X_scaled = scaler.transform(X_all)
    else:
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X_all)
        joblib.dump(scaler, scaler_path)

    X_seq, y_seq = [], []
    for i in range(len(X_scaled) - seq_len):
        X_seq.append(X_scaled[i:i+seq_len])
        y_seq.append(X_scaled[i+seq_len, feature_cols.index("Close")])
    X_seq, y_seq = np.array(X_seq), np.array(y_seq)

    if len(X_seq) == 0:
        return {"status": "not_enough_data", "mse": None, "examples_trained": 0, "model_path": None}

    split = int(0.8 * len(X_seq))
    X_train, X_val = X_seq[:split], X_seq[split:]
    y_train, y_val = y_seq[:split], y_seq[split:]

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(seq_len, X_seq.shape[2])),
        LSTM(32),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1, activation="linear")
    ])
    model.compile(optimizer="adam", loss="mse")
    es = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=epochs, batch_size=batch_size, callbacks=[es], verbose=1)

    y_pred = model.predict(X_val).flatten()
    mse = float(mean_squared_error(y_val, y_pred))

    model.save(model_dir)

    return {
        "status": "trained_lstm",
        "mse": mse,
        "examples_trained": len(X_train),
        "model_path": model_dir,
        "scaler_path": scaler_path
    }
