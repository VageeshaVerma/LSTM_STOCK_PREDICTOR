import React, { useState, useMemo } from "react";
import axios from "axios";
import StockChart from "../components/StockChart";

export default function Predict() {
  const [ticker, setTicker] = useState("AAPL");
  const [horizon, setHorizon] = useState(5);
  const [stockHistory, setStockHistory] = useState([]);
  const [preds, setPreds] = useState({ baseline: [], lstm: [], dates: [], metrics: {} });
  const [loading, setLoading] = useState(false);
  const [training, setTraining] = useState(false);

  // Load historical stock data
  const loadHistory = async () => {
    if (!ticker) return alert("Enter a ticker");
    setLoading(true);
    try {
      const resp = await axios.get(
        `http://localhost:5000/api/price-history?ticker=${ticker}&period=6mo&horizon=${horizon}`
      );
      setStockHistory(resp.data.history || []);
      setPreds({ baseline: [], lstm: [], dates: [], metrics: {} });
    } catch (e) {
      console.error(e);
      alert("Error loading history");
    } finally {
      setLoading(false);
    }
  };

  // Train model
  const trainModel = async () => {
    if (!ticker) return alert("Enter a ticker");
    setTraining(true);
    setLoading(true);
    try {
      const resp = await axios.post("http://localhost:5000/api/train", {
        ticker,
        seq_len: 30,
        epochs: 50,
        batch_size: 32
      });
      alert(`Training complete: ${resp.data.train_result.status}`);
    } catch (e) {
      console.error(e);
      alert("Error training model");
    } finally {
      setTraining(false);
      setLoading(false);
    }
  };

  // Get predictions
  const doPredict = async () => {
    if (!ticker || horizon <= 0 || !stockHistory.length)
      return alert("Load history and enter valid inputs");
    if (training) return alert("Model training in progress. Please wait.");
    setLoading(true);
    try {
      const resp = await axios.post("http://localhost:5000/api/predict", {
        ticker,
        horizon,
        seq_len: 30
      });
      setPreds({
        baseline: resp.data.predictions.baseline,
        lstm: resp.data.predictions.lstm,
        dates: resp.data.predictions.dates,
        metrics: resp.data.metrics || {}
      });
    } catch (e) {
      console.error(e);
      alert("Error predicting");
    } finally {
      setLoading(false);
    }
  };

  // Merge history + predictions and show only last `horizon` days
  const displayData = useMemo(() => {
    const histData = stockHistory.map(d => ({
      date: new Date(d.Date).toLocaleDateString(),
      actual: Number(d.Close),
      baseline: null,
      lstm: null
    }));

    const predData = preds.dates.map((d, i) => ({
      date: new Date(d).toLocaleDateString(),
      actual: null,
      baseline: preds.baseline[i] ?? null,
      lstm: preds.lstm[i] ?? null
    }));

    const merged = [...histData, ...predData];
    return merged.slice(-horizon); // keep only last `horizon` days
  }, [stockHistory, preds, horizon]);

  return (
    <div>
      <h2>Predict Stock Prices</h2>

      <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
        <input
          value={ticker}
          onChange={e => setTicker(e.target.value.toUpperCase())}
          placeholder="Ticker"
        />
        <input
          type="number"
          value={horizon}
          min={1}
          onChange={e => setHorizon(Number(e.target.value))}
          placeholder="No. of days"
        />
        <button onClick={loadHistory} disabled={loading}>Load History</button>
        <button onClick={trainModel} disabled={loading || training}>
          {training ? "Training..." : "Train Model"}
        </button>
        <button onClick={doPredict} disabled={loading || training}>Predict</button>
      </div>

      {loading && <div>Loading...</div>}

      {displayData.length > 0 && <StockChart data={displayData} />}
        {preds.metrics && (
            <div style={{
              marginTop: 20,
              padding: 16,
              borderRadius: 12,
              backgroundColor: "#1f2937", // dark card background
              color: "#f3f4f6",           // light text
              boxShadow: "0 4px 12px rgba(0,0,0,0.3)"
      }}>
      <h3 style={{ marginBottom: 12, fontSize: "1.25rem", borderBottom: "1px solid #374151", paddingBottom: 6 }}>
       Prediction Metrics
      </h3>

      <div style={{ display: "flex", gap: 24, flexWrap: "wrap" }}>
       <div style={{ flex: 1, minWidth: 150 }}>
        <h4 style={{ marginBottom: 6, color: "#10b981" }}>Baseline</h4>
        <p style={{ margin: 0 }}>MSE: {preds.metrics.baseline_mse ?? "-"}</p>
        <p style={{ margin: 0 }}>RMSE: {preds.metrics.baseline_rmse ?? "-"}</p>
        <p style={{ margin: 0 }}>R²: {preds.metrics.baseline_r2 ?? "-"}</p>
       </div>

      <div style={{ flex: 1, minWidth: 150 }}>
        <h4 style={{ marginBottom: 6, color: "#f59e0b" }}>LSTM</h4>
        <p style={{ margin: 0 }}>MSE: {preds.metrics.lstm_mse ?? "-"}</p>
        <p style={{ margin: 0 }}>RMSE: {preds.metrics.lstm_rmse ?? "-"}</p>
        <p style={{ margin: 0 }}>R²: {preds.metrics.lstm_r2 ?? "-"}</p>
      </div>
    </div>
  </div>

          )}
      {displayData.length > 0 && (
        <div style={{ marginTop: 20, overflowX: "auto" }}>
          <h3>Actual vs Predicted (Next {horizon} Days)</h3>
          <table
            border="1"
            cellPadding="6"
            style={{
              borderCollapse: "collapse",
              width: "100%",
              minWidth: "600px"
            }}
          >
            <thead>
              <tr>
                <th>Date</th>
                <th>Actual</th>
                <th>Baseline Pred</th>
                <th>LSTM Pred</th>
              </tr>
            </thead>
            <tbody>
              {displayData.map((row, idx) => (
                <tr key={idx}>
                  <td>{row.date}</td>
                  <td>{row.actual !== null ? row.actual.toFixed(2) : "-"}</td>
                  <td>{row.baseline !== null ? row.baseline.toFixed(2) : "-"}</td>
                  <td>{row.lstm !== null ? row.lstm.toFixed(2) : "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>

         
        </div>
      )}
    </div>
  );
}
