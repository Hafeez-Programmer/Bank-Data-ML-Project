import React from 'react';
import { CheckCircle2, Sparkles } from 'lucide-react';

function formatMoney(val) {
  return `$${Math.round(val || 0).toLocaleString()}`;
}

export default function PredictionSummaryCard({ summary, evaluatedFile }) {
  if (!summary) return null;

  const groups = [
    {
      key: 'approved',
      name: 'Predicted Approved (1)',
      desc: 'Applications approved by Decision Tree',
      count: summary.approved_count,
      pct: summary.approved_pct,
      avgAmount: summary.avg_approved_loan_amount,
      color: '#16a34a',
    },
    {
      key: 'non-approved',
      name: 'Predicted Non-Approved (0)',
      desc: 'Applications declined / non-approved',
      count: summary.non_approved_count,
      pct: summary.non_approved_pct,
      avgAmount: summary.avg_non_approved_loan_amount,
      color: '#dc2626',
    },
  ];

  const confidenceTiers = [
    {
      label: 'High Confidence (>= 90%)',
      count: summary.high_confidence_count ?? 0,
      pct: summary.high_confidence_pct ?? 0,
      tone: 'teal',
    },
    {
      label: 'Medium Confidence (70–89%)',
      count: summary.medium_confidence_count ?? 0,
      pct: summary.medium_confidence_pct ?? 0,
      tone: 'blue',
    },
    {
      label: 'Uncertain / Borderline (< 70%)',
      count: summary.low_confidence_count ?? 0,
      pct: summary.low_confidence_pct ?? 0,
      tone: 'violet',
    },
  ];

  const ownershipList = summary.by_home_ownership || [];

  return (
    <section className="card" aria-label="Live Prediction Summary">
      <div className="card-header">
        <div>
          <h3 className="card-title">
            <CheckCircle2 size={16} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Live Prediction Summary (Uploaded CSV)
          </h3>
          <p className="card-subtitle">
            Computed directly across all {summary.total_records.toLocaleString()} rows in{' '}
            <code>{evaluatedFile}</code>
          </p>
        </div>
        <div className="accuracy-pill">
          <Sparkles size={14} />
          Avg Confidence: <strong>{(summary.avg_confidence * 100).toFixed(2)}%</strong>
        </div>
      </div>

      <div className="cluster-bars">
        {groups.map((g) => (
          <div key={g.key} className="cluster-row">
            <div className="cluster-row-head">
              <div>
                <span className="cluster-name">{g.name}</span>
                <span className="cluster-desc"> — {g.desc}</span>
              </div>
              <div className="cluster-numbers">
                <strong>{g.count.toLocaleString()}</strong> ({g.pct}%)
              </div>
            </div>
            <div className="cluster-track">
              <div
                className="cluster-fill"
                style={{ width: `${Math.min(100, g.pct)}%`, backgroundColor: g.color }}
              />
            </div>
            <div className="cluster-submeta">
              <span>Avg Loan Amount: {formatMoney(g.avgAmount)}</span>
              {g.key === 'approved' && (
                <span>Total Approved Volume: {formatMoney(summary.total_approved_loan_amount)}</span>
              )}
            </div>
          </div>
        ))}
      </div>

      <div className="analytics-two-col" style={{ marginTop: 20 }}>
        <div>
          <h4 className="field-label" style={{ marginBottom: 10 }}>
            Confidence Breakdown (Uploaded CSV)
          </h4>
          <div className="cluster-bars">
            {confidenceTiers.map((tier) => (
              <div key={tier.label} className={`metric-tile ${tier.tone}`}>
                <div className="metric-tile-top">
                  <span className="metric-label">{tier.label}</span>
                  <span className="metric-value">
                    {tier.count.toLocaleString()} ({tier.pct}%)
                  </span>
                </div>
                <div className="metric-bar-track">
                  <div
                    className="metric-bar-fill"
                    style={{ width: `${Math.min(100, tier.pct)}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        {ownershipList.length > 0 && (
          <div>
            <h4 className="field-label" style={{ marginBottom: 10 }}>
              Predicted Approval Rate by Home Ownership
            </h4>
            <div className="ownership-list">
              {ownershipList.map((item) => {
                const declinedRate = Math.max(0, 100 - item.approval_rate);
                return (
                  <div key={item.home_ownership}>
                    <div className="ownership-head">
                      <span className="ownership-label">{item.home_ownership}</span>
                      <span className="ownership-total">
                        {item.approved_count.toLocaleString()} / {item.total_count.toLocaleString()} approved (
                        <strong>{item.approval_rate}%</strong>)
                      </span>
                    </div>
                    <div className="stacked-bar">
                      <div
                        style={{
                          width: `${Math.min(100, item.approval_rate)}%`,
                          backgroundColor: '#16a34a',
                        }}
                      />
                      <div
                        style={{
                          width: `${Math.min(100, declinedRate)}%`,
                          backgroundColor: '#dc2626',
                        }}
                      />
                    </div>
                    <div className="stacked-legend">
                      <span>
                        <i style={{ backgroundColor: '#16a34a' }} /> Approved:{' '}
                        {item.approved_count.toLocaleString()}
                      </span>
                      <span>
                        <i style={{ backgroundColor: '#dc2626' }} /> Non-Approved:{' '}
                        {item.non_approved_count.toLocaleString()}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
