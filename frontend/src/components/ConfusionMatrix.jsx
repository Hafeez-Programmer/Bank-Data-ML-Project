import React from 'react';

export default function ConfusionMatrix({ matrix, datasetId }) {
  if (!matrix) return null;

  const total = matrix.tp + matrix.fp + matrix.fn + matrix.tn;
  const pct = (n) => (total > 0 ? `${((n / total) * 100).toFixed(2)}%` : '0.00%');

  const isFraud = datasetId === 'credit_card_fraud_detection';
  const posLabel = isFraud ? 'Fraud (1)' : 'Approved (1)';
  const negLabel = isFraud ? 'Legit (0)' : 'Non-Appr (0)';

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h3 className="card-title">Confusion Matrix</h3>
          <p className="card-subtitle">
            Predicted vs. Actual counts across {total.toLocaleString()} test rows
          </p>
        </div>
      </div>

      <div className="cm-wrapper">
        <div className="cm-axis-top">Predicted Class</div>
        <div className="cm-body">
          <div className="cm-axis-left">Actual Class</div>
          <div className="cm-grid">
            <div className="cm-corner" />
            <div className="cm-col-header">{posLabel}</div>
            <div className="cm-col-header">{negLabel}</div>

            <div className="cm-row-header">{posLabel}</div>
            <div className="cm-cell cm-tp">
              <span className="cm-tag">TP</span>
              <span className="cm-count">{matrix.tp.toLocaleString()}</span>
              <span className="cm-pct">{pct(matrix.tp)}</span>
            </div>
            <div className="cm-cell cm-fn">
              <span className="cm-tag">FN</span>
              <span className="cm-count">{matrix.fn.toLocaleString()}</span>
              <span className="cm-pct">{pct(matrix.fn)}</span>
            </div>

            <div className="cm-row-header">{negLabel}</div>
            <div className="cm-cell cm-fp">
              <span className="cm-tag">FP</span>
              <span className="cm-count">{matrix.fp.toLocaleString()}</span>
              <span className="cm-pct">{pct(matrix.fp)}</span>
            </div>
            <div className="cm-cell cm-tn">
              <span className="cm-tag">TN</span>
              <span className="cm-count">{matrix.tn.toLocaleString()}</span>
              <span className="cm-pct">{pct(matrix.tn)}</span>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
