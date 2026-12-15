import React from 'react';
import { AlertTriangle, Sparkles } from 'lucide-react';

export default function ClusterChart({ result }) {
  if (!result || !result.cluster_counts) return null;

  const { cluster_counts, segment_profiles, silhouette_score, flagged_pending_installments_2yr } =
    result;

  return (
    <div className="analytics-two-col">
      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">K-Means Cluster Distribution</h3>
            <p className="card-subtitle">
              Borrower segmentation &amp; 2-year pending mortgage installment flags
            </p>
          </div>
          <div className="accuracy-pill">
            <Sparkles size={14} />
            Silhouette: <strong>{silhouette_score}</strong>
          </div>
        </div>

        <div className="cluster-bars">
          {cluster_counts.map((c) => (
            <div key={c.cluster} className="cluster-row">
              <div className="cluster-row-head">
                <div>
                  <span className="cluster-name">{c.cluster}</span>
                  <span className="cluster-desc"> — {c.label}</span>
                </div>
                <div className="cluster-numbers">
                  <strong>{c.count.toLocaleString()}</strong> ({c.percentage}%)
                </div>
              </div>
              <div className="cluster-track">
                <div
                  className="cluster-fill"
                  style={{ width: `${c.percentage}%`, backgroundColor: c.color }}
                />
              </div>
              <div className="cluster-submeta">
                <span>Avg Loan: ${c.avg_loan_amount.toLocaleString()}</span>
                <span className="flag-badge">
                  <AlertTriangle size={12} /> {c.pending_2yr_flags} flagged (2yr pending)
                </span>
              </div>
            </div>
          ))}
        </div>

        <div className="cluster-footer-note">
          Total accounts flagged with 2-year pending mortgage installments:{' '}
          <strong>{flagged_pending_installments_2yr.toLocaleString()}</strong>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">Home-Ownership Breakdown</h3>
            <p className="card-subtitle">
              Distribution of MORTGAGE, RENT, and OWN across clusters
            </p>
          </div>
        </div>

        <div className="ownership-list">
          {(segment_profiles || []).map((seg) => {
            const c0 = seg.cluster0 || 0;
            const c1 = seg.cluster1 || 0;
            const c2 = seg.cluster2 || 0;
            const hasC2 = typeof seg.cluster2 === 'number';
            const total = c0 + c1 + c2 || 1;
            const p0 = (c0 / total) * 100;
            const p1 = (c1 / total) * 100;
            const p2 = (c2 / total) * 100;

            return (
              <div key={seg.ownership} className="ownership-row">
                <div className="ownership-head">
                  <span className="ownership-label">{seg.ownership}</span>
                  <span className="ownership-total">{(c0 + c1 + c2).toLocaleString()} borrowers</span>
                </div>
                <div
                  className="stacked-bar"
                  title={
                    hasC2
                      ? `C0: ${c0}, C1: ${c1}, C2: ${c2}`
                      : `C0: ${c0}, C1: ${c1}`
                  }
                >
                  <div style={{ width: `${p0}%`, backgroundColor: '#2563eb' }} />
                  <div style={{ width: `${p1}%`, backgroundColor: '#0d9488' }} />
                  {hasC2 && <div style={{ width: `${p2}%`, backgroundColor: '#6366f1' }} />}
                </div>
                <div className="stacked-legend">
                  <span><i style={{ background: '#2563eb' }} /> C0: {c0.toLocaleString()}</span>
                  <span><i style={{ background: '#0d9488' }} /> C1: {c1.toLocaleString()}</span>
                  {hasC2 && (
                    <span><i style={{ background: '#6366f1' }} /> C2: {c2.toLocaleString()}</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
