// src/pages/Home.jsx
import React from "react";
import heroBg from "../assets/hero-bg.jpg"; // put your image here

export default function Home() {
  const cards = [
    {
      title: "How It Works",
      description:
        "Load historical stock data, train AI models, and predict future prices using Baseline and LSTM models.",
      color: "#2563eb"
    },
    {
      title: "Features",
      description:
        "Interactive charts, performance metrics, historical tables, and model training for custom tickers.",
      color: "#10b981"
    },
    {
      title: "About",
      description:
        "Built for traders & learners — visualize trends, compare models, and gain better intuition from data.",
      color: "#f59e0b"
    },
    {
      title: "Tips",
      description:
        "Cross-check predictions; use these results as guidance — not financial advice.",
      color: "#ec4899"
    }
  ];

  return (
    <>
      {/* Full-bleed hero */}
      <header
        className="hero"
        style={{
          backgroundImage: `url(${heroBg})`,
          backgroundSize: "cover",
          backgroundPosition: "center",
        }}
      >
        <div className="hero-inner">
          <h1 className="hero-title">Stock Price Predictor</h1>
          <p className="hero-sub">
            Forecast tomorrow's price ranges with explainable baseline models and a tuned LSTM — explore patterns, train models, and visualize predictions.
          </p>

          <div className="hero-cta" style={{ marginTop: 20 }}>
            <a href="/predict">
              <button className="primary">Try Predict</button>
            </a>
            <a href="/news">
              <button className="ghost">Market News</button>
            </a>
          </div>
        </div>
      </header>

      {/* Cards section — normal page background */}
      <section className="section">
        <div className="container">
          <div style={{ marginBottom: 18, display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
            <div>
              <h2 style={{ marginBottom: 6 }}>Welcome</h2>
              <p style={{ color: "var(--muted)" }}>
                Discover patterns in historical data, train models with your data, and compare Baseline vs LSTM forecasts.
              </p>
            </div>
            <div style={{ display: "flex", gap: 8 }}>
              <span className="badge">Dark theme</span>
              <span className="badge">Realtime-ish</span>
            </div>
          </div>

          <div className="cards-grid">
            {cards.map((c, i) => (
              <div key={i} className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <h3 className="card-title" style={{ color: c.color }}>{c.title}</h3>
                  <span className="card-badge" style={{ background: c.color }}>Info</span>
                </div>
                <p className="card-desc">{c.description}</p>
              </div>
            ))}
          </div>
        </div>
      </section>
    </>
  );
}
