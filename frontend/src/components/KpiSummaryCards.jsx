import React from 'react';
import { FileCheck2, Layers, Gauge } from 'lucide-react';

export default function KpiSummaryCards({ result }) {
  if (!result) return null;

  const { summary, dataset_name, model_used, evaluated_file } = result;

  return (
    <section className="kpi-grid" aria-label="KPI Summary">
      <div className="kpi-card">
        <div className="kpi-icon-wrap blue">
          <FileCheck2 size={20} />
        </div>
        <div className="kpi-body">
          <div className="kpi-label">Total Test Records</div>
          <div className="kpi-value">
            {summary.total_test_records.toLocaleString()}
          </div>
          <div className="kpi-meta">
            Source: <code>{evaluated_file}</code>
          </div>
        </div>
      </div>

      <div className="kpi-card">
        <div className="kpi-icon-wrap indigo">
          <Layers size={20} />
        </div>
        <div className="kpi-body">
          <div className="kpi-label">Active Dataset &amp; Features</div>
          <div className="kpi-value">{summary.feature_count} Features</div>
          <div className="kpi-meta">
            <code>{dataset_name}</code>
          </div>
        </div>
      </div>

      <div className="kpi-card">
        <div className="kpi-icon-wrap emerald">
          <Gauge size={20} />
        </div>
        <div className="kpi-body">
          <div className="kpi-label">Execution Status</div>
          <div className="kpi-value">{summary.processing_time_ms} ms</div>
          <div className="kpi-meta">
            <span className="status-dot-green" /> {model_used} •{' '}
            {result.is_simulated ? 'Preview' : 'Live FastAPI'}
          </div>
        </div>
      </div>
    </section>
  );
}
