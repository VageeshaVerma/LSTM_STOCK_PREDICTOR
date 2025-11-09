# backend/app.py
import os
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS
from model.model import load_model_and_predict
from model.train import train_baseline_and_lstm
from data.data_loader import fetch_history_df
from model.utils import compute_sma, compute_rsi
import pandas as pd
import joblib
import logging
from dotenv import load_dotenv
load_dotenv() 

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
CORS(app, origins=["http://localhost:5173"])

# --- Routes ---------------------------------------------------------------
FINNHUB_API_KEY = os.getenv("FINNHUB_API_KEY")

@app.route("/api/news", methods=["GET"])
def get_news():
    ticker = request.args.get("ticker", "").upper()
    if not ticker:
        return {"error": "Ticker is required"}, 400

    try:
        today = pd.Timestamp.today()
        from_date = today - pd.Timedelta(days=7)
        url = f"https://finnhub.io/api/v1/company-news?symbol={ticker}&from={from_date.date()}&to={today.date()}&token={FINNHUB_API_KEY}"
        resp = requests.get(url)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        return {"error": str(e)}, 500

@app.route("/api/price-history", methods=["GET"])
def price_history():
    ticker = request.args.get("ticker", "").upper()
    period = request.args.get("period", "6mo")
    horizon = request.args.get("horizon", None)

    if not ticker:
        return jsonify({"error": "Ticker is required"}), 400

    df = fetch_history_df(ticker, period=period)
    if df is None or df.empty:
        return jsonify({"error": f"No historical data for {ticker}"}), 400

    df = df.reset_index(drop=True)
    if "Date" not in df.columns:
        df.rename(columns={df.columns[0]: "Date"}, inplace=True)

    df["Date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d")

    if horizon is not None:
        try:
            horizon = int(horizon)
            if horizon > 0:
                df = df.tail(horizon)
        except ValueError:
            pass

    return jsonify({"ticker": ticker, "history": df.to_dict(orient="records")})

@app.route("/api/predict", methods=["POST", "GET"])
def predict():
    # POST preferred: JSON body. For GET, accept query params.
    data = request.get_json(silent=True) or {}
    if request.method == "GET":
        # override with query params if present
        args = request.args
        data = {**data, **args.to_dict()}

    ticker = (data.get("ticker") or "").upper()
    try:
        horizon = int(data.get("horizon", 5))
    except Exception:
        horizon = 5
    try:
        seq_len = int(data.get("seq_len", 30))
    except Exception:
        seq_len = 30
    period = data.get("period", "6mo")

    if not ticker:
        return jsonify({"error": "Ticker is required."}), 400
    if horizon <= 0:
        return jsonify({"error": "Horizon must be > 0."}), 400

    preds = load_model_and_predict(ticker=ticker, horizon=horizon, seq_len=seq_len, period=period)
    if "error" in preds:
        logger.error("Prediction error for %s: %s", ticker, preds.get("error"))
        return jsonify({"error": preds["error"]}), 500

    # Try to fetch metrics from stored model training if available
    metrics_path = os.path.join("models", f"{ticker}_metrics.joblib")
    metrics = preds.get("metrics", {})
    if os.path.exists(metrics_path):
        try:
            saved_metrics = joblib.load(metrics_path)
            metrics.update(saved_metrics)
        except Exception as e:
            logger.warning("Failed to load saved metrics: %s", e)

    response = {
        "ticker": ticker,
        "predictions": {
            "baseline": preds.get("baseline", []),
            "lstm": preds.get("lstm", []),
            "dates": preds.get("dates", [])
        },
        "metrics": metrics
    }
    return jsonify(response)

@app.route("/api/train", methods=["POST"])
def train():
    data = request.get_json(silent=True) or {}
    ticker = (data.get("ticker") or "").upper()
    try:
        seq_len = int(data.get("seq_len", 30))
    except Exception:
        seq_len = 30
    try:
        epochs = int(data.get("epochs", 50))
    except Exception:
        epochs = 50
    try:
        batch_size = int(data.get("batch_size", 32))
    except Exception:
        batch_size = 32
    period = data.get("period", "2y")

    if not ticker:
        return jsonify({"error": "Ticker is required."}), 400

    result = train_baseline_and_lstm(ticker, period=period, seq_len=seq_len, epochs=epochs, batch_size=batch_size)

    # Save metrics separately to reuse in prediction
    metrics = {
        "baseline_mse": result.get("baseline_mse"),
        "baseline_rmse": result.get("baseline_rmse"),
        "baseline_r2": result.get("baseline_r2"),
        "lstm_mse": result.get("lstm_mse"),
        "lstm_rmse": result.get("lstm_rmse"),
        "lstm_r2": result.get("lstm_r2"),
    }
    try:
        joblib.dump(metrics, os.path.join("models", f"{ticker}_metrics.joblib"))
    except Exception as e:
        logger.warning("Unable to save metrics: %s", e)

    return jsonify({"ticker": ticker, "train_result": result})

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
