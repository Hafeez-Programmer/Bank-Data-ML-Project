import React from 'react';

function formatPercent(val) {
  return `${(val * 100).toFixed(2)}%`;
}

export default function MetricsGrid({ metrics }) {
  if (!metrics) return null;

  const cards = [
    {
      label: 'Precision',
      value: metrics.precision,
      desc: 'TP / (TP + FP) — Positive predictive value',
      tone: 'blue',
    },
    {
      label: 'Recall',
      value: metrics.recall,
      desc: 'TP / (TP + FN) — True positive sensitivity',
      tone: 'indigo',
    },
    {
      label: 'Specificity',
      value: metrics.specificity,
      desc: 'TN / (TN + FP) — True negative rate',
      tone: 'teal',
    },
    {
      label: 'F1-Score',
      value: metrics.f1_score,
      desc: 'Harmonic mean of Precision & Recall',
      tone: 'violet',
    },
  ];

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">Classification Performance Metrics</h3>
          <p className="card-subtitle">
            2&times;2 evaluation breakdown on unseen test split
          </p>
        </div>
        <div className="accuracy-pill">
          Overall Accuracy: <strong>{formatPercent(metrics.accuracy)}</strong>
        </div>
      </div>

      <div className="metrics-2x2-grid">
        {cards.map((item) => (
          <div key={item.label} className={`metric-tile ${item.tone}`}>
            <div className="metric-tile-top">
              <span className="metric-label">{item.label}</span>
              <span className="metric-value">{formatPercent(item.value)}</span>
            </div>
            <div className="metric-bar-track">
              <div
                className="metric-bar-fill"
                style={{ width: `${Math.min(100, item.value * 100)}%` }}
              />
            </div>
            <div className="metric-desc">{item.desc}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
