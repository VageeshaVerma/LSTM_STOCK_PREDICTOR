import React, { useState, useEffect } from "react";
import axios from "axios";

export default function News() {
  const [ticker, setTicker] = useState("AAPL"); // default ticker
  const [news, setNews] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const API_KEY = "YOUR_FINNHUB_API_KEY"; // replace with your key

  const fetchNews = async () => {
    if (!ticker) return alert("Enter a ticker");
    setLoading(true);
    setError(null);

    try {
      const today = new Date();
      const fromDate = new Date();
      fromDate.setDate(today.getDate() - 7); // last 7 days

      const resp = await axios.get(
        `http://localhost:5000/api/news?ticker=${ticker}`
      );
      setNews(resp.data);
    } catch (e) {
      console.error(e);
      setError("Failed to fetch news");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchNews();
  }, []); // fetch on mount

  return (
    <div style={{ padding: "20px" }}>
      <h2>Latest News for {ticker}</h2>
      
      <div style={{ marginBottom: "20px" }}>
        <input
          type="text"
          value={ticker}
          onChange={(e) => setTicker(e.target.value.toUpperCase())}
          placeholder="Enter ticker"
        />
        <button onClick={fetchNews} disabled={loading} style={{ marginLeft: 8 }}>
          {loading ? "Loading..." : "Fetch News"}
        </button>
      </div>

      {error && <p style={{ color: "red" }}>{error}</p>}

      <div style={{ display: "grid", gap: 20 }}>
        {news.length === 0 && !loading && <p>No news found for this ticker.</p>}
        {news.map((item, idx) => (
          <div
            key={idx}
            style={{
              padding: 15,
              borderRadius: 8,
              boxShadow: "0 2px 6px rgba(0,0,0,0.2)",
              backgroundColor: "#1f1f1f",
              color: "white",
            }}
          >
            <a
              href={item.url}
              target="_blank"
              rel="noopener noreferrer"
              style={{ fontSize: 16, fontWeight: "bold", color: "#00bfff" }}
            >
              {item.headline}
            </a>
            <p style={{ fontSize: 14, marginTop: 5 }}>
              {item.source} | {new Date(item.datetime * 1000).toLocaleDateString()}
            </p>
            <p style={{ fontSize: 14, marginTop: 5 }}>{item.summary}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
