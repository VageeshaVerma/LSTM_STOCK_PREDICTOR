import React from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
} from "recharts";

// Custom tooltip for dark theme
const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload && payload.length) {
    return (
      <div style={{
        backgroundColor: "#1e1e1e",
        color: "#fff",
        padding: "10px",
        borderRadius: "8px",
        border: "1px solid #444",
        fontSize: "14px",
      }}>
        <p>{`Date: ${label}`}</p>
        {payload.map((p) => (
          <p key={p.dataKey} style={{ color: p.stroke }}>{`${p.name}: ${p.value.toFixed(2)}`}</p>
        ))}
      </div>
    );
  }
  return null;
};

export default function StockChart({ data = [] }) {
  const chartData = data.map(d => ({
    date: d.date,
    actual: d.actual,
    baseline: d.baseline,
    lstm: d.lstm
  }));

  return (
    <div className="chart-container">
      <ResponsiveContainer>
        <LineChart data={chartData}>
          <defs>
            <linearGradient id="baselineGradient" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="#82ca9d" stopOpacity={0.3}/>
              <stop offset="100%" stopColor="#82ca9d" stopOpacity={1}/>
            </linearGradient>
            <linearGradient id="lstmGradient" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="#ff7300" stopOpacity={0.3}/>
              <stop offset="100%" stopColor="#ff7300" stopOpacity={1}/>
            </linearGradient>
            <linearGradient id="actualGradient" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0%" stopColor="#8884d8" stopOpacity={0.3}/>
              <stop offset="100%" stopColor="#8884d8" stopOpacity={1}/>
            </linearGradient>
          </defs>

          <CartesianGrid strokeDasharray="3 3" stroke="#333" />
          <XAxis dataKey="date" stroke="#bbb" />
          <YAxis stroke="#bbb" domain={['auto','auto']} />
          <Tooltip content={<CustomTooltip />} />
          <Legend />
          
          <Line
            type="monotone"
            dataKey="actual"
            stroke="url(#actualGradient)"
            dot={false}
            strokeWidth={2}
            name="Actual"
            isAnimationActive={true}
            animationDuration={1000}
          />
          <Line
            type="monotone"
            dataKey="baseline"
            stroke="url(#baselineGradient)"
            dot={false}
            strokeWidth={2}
            name="Baseline Pred"
            strokeDasharray="5 5"
            isAnimationActive={true}
            animationDuration={1000}
          />
          <Line
            type="monotone"
            dataKey="lstm"
            stroke="url(#lstmGradient)"
            dot={false}
            strokeWidth={2}
            name="LSTM Pred"
            strokeDasharray="2 6"
            isAnimationActive={true}
            animationDuration={1000}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
