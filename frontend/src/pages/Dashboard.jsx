import React, { useEffect, useState } from 'react';
import { Download, ChevronLeft, ChevronRight, CheckCircle2, Info, AlertCircle, Layers, RotateCcw } from 'lucide-react';
import Sidebar from '../components/Sidebar';
import TestUploadForm from '../components/TestUploadForm';
import KpiSummaryCards from '../components/KpiSummaryCards';
import MetricsGrid from '../components/MetricsGrid';
import ConfusionMatrix from '../components/ConfusionMatrix';
import ClusterChart from '../components/ClusterChart';
import PredictionSummaryCard from '../components/PredictionSummaryCard';
import {
  DATASET_CONFIGS,
  checkBackendHealth,
  fetchDatasetVersions,
  resetDashboardAndDatasets,
  runModelEvaluation,
  trainFromRawDataset,
} from '../api/mlApiClient';

const ROWS_PER_PAGE = 5;

export default function Dashboard() {
  const [selectedDatasetId, setSelectedDatasetId] = useState('loan_data_unsupervised');
  const [activeSection, setActiveSection] = useState('eval-accuracy');
  const [versions, setVersions] = useState([]);
  const [activeVersion, setActiveVersion] = useState(null);
  const [result, setResult] = useState(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [apiError, setApiError] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [page, setPage] = useState(1);

  const loadVersionsForDataset = async (datasetId) => {
    try {
      const data = await fetchDatasetVersions(datasetId);
      const list = data?.versions || [];
      setVersions(list);
      if (list.length > 0) {
        const latest = list[list.length - 1];
        setActiveVersion(latest.version);
        setResult(latest);
      } else {
        setActiveVersion(null);
        setResult(null);
      }
    } catch {
      setVersions([]);
      setActiveVersion(null);
      setResult(null);
    }
  };

  useEffect(() => {
    checkBackendHealth()
      .then(() => {
        setBackendOnline(true);
        loadVersionsForDataset(selectedDatasetId);
      })
      .catch(() => setBackendOnline(false));
  }, []);

  const activeConfig =
    DATASET_CONFIGS.find((d) => d.id === selectedDatasetId) || DATASET_CONFIGS[0];

  const handleSelectDataset = async (datasetId) => {
    setSelectedDatasetId(datasetId);
    setPage(1);
    setApiError('');
    await loadVersionsForDataset(datasetId);
  };

  const handleRunTraining = async (datasetId, uploadedFile) => {
    setIsLoading(true);
    setApiError('');
    setPage(1);
    try {
      const res = await trainFromRawDataset(datasetId, uploadedFile);
      const list = res?.versions || [res];
      setVersions(list);
      setActiveVersion(res.version);
      setResult(res);
      setBackendOnline(true);
      return true;
    } catch (err) {
      setApiError(err.message || 'Failed to split and train on uploaded raw dataset.');
      return false;
    } finally {
      setIsLoading(false);
    }
  };

  const handleRunPrediction = async (datasetId, uploadedFile) => {
    setIsLoading(true);
    setApiError('');
    setPage(1);
    try {
      const res = await runModelEvaluation(datasetId, uploadedFile);
      setActiveVersion(null);
      setResult(res);
      setBackendOnline(true);
      return true;
    } catch (err) {
      setApiError(err.message || 'Failed to run prediction on uploaded CSV.');
      return false;
    } finally {
      setIsLoading(false);
    }
  };

  const handleSelectVersion = (verObj) => {
    setActiveVersion(verObj.version);
    setResult(verObj);
    setPage(1);
  };

  const handleClearUploadedData = () => {
    setApiError('');
  };

  const handleResetDashboard = async () => {
    setIsLoading(true);
    setApiError('');
    try {
      await resetDashboardAndDatasets();
      setVersions([]);
      setActiveVersion(null);
      setResult(null);
      setPage(1);
    } catch (err) {
      setApiError(err.message || 'Failed to reset datasets and dashboard.');
    } finally {
      setIsLoading(false);
    }
  };

  const nextVersionLabel = `v${versions.length + 1}`;

  const handleSelectSection = (navId, sectionId) => {
    setActiveSection(navId);
    const el = document.getElementById(sectionId);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  const predictions = result?.predictions_preview || [];
  const totalPages = Math.max(1, Math.ceil(predictions.length / ROWS_PER_PAGE));
  const paginatedRows = predictions.slice(
    (page - 1) * ROWS_PER_PAGE,
    page * ROWS_PER_PAGE
  );

  const handleExportCsv = () => {
    if (!predictions.length) return;
    const isClustering = result.task_type === 'clustering';
    const headers = isClustering
      ? ['row_id', 'predicted_cluster', 'label', 'home_ownership', 'amount', 'flag', 'confidence']
      : ['row_id', 'actual', 'predicted', 'label', 'amount', 'confidence'];

    const csvLines = [
      headers.join(','),
      ...predictions.map((row) =>
        isClustering
          ? [
              row.row_id,
              row.predicted,
              row.label,
              row.home_ownership || '',
              `"${row.amount || ''}"`,
              row.flag || '',
              row.confidence,
            ].join(',')
          : [
              row.row_id,
              row.actual ?? '',
              row.predicted,
              row.label,
              `"${row.amount || ''}"`,
              row.confidence,
            ].join(',')
      ),
    ];

    const blob = new Blob([csvLines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `${result.dataset_name}_predictions.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  const getBadgeClass = (label) => {
    if (label === 'Fraud' || label === 'Non-Approved') return 'badge-danger';
    if (label === 'Legitimate' || label === 'Approved') return 'badge-success';
    return 'badge-info';
  };

  return (
    <div className="app-shell">
      <Sidebar
        activeDatasetId={selectedDatasetId}
        activeSection={activeSection}
        backendOnline={backendOnline}
        onSelectDataset={handleSelectDataset}
        onSelectSection={handleSelectSection}
      />

      <main className="main-workspace">
        <header className="topbar">
          <div>
            <h1 className="page-title">Bank Data ML Evaluation Dashboard</h1>
            <p className="page-subtitle">
              Active Workspace: <strong>{activeConfig.label}</strong> ({activeConfig.modelName})
            </p>
          </div>
          <div className="topbar-badges">
            <span className="pill-neutral">
              <Info size={14} />{' '}
              {result
                ? result.version
                  ? `Trained (${result.version})`
                  : 'Live Prediction'
                : 'Awaiting Dataset Upload'}
            </span>
            <button
              type="button"
              className="reset-btn"
              disabled={isLoading}
              onClick={handleResetDashboard}
              title="Remove all datasets from raw/train/test and reset dashboard"
            >
              <RotateCcw size={14} />
              <span>Reset</span>
            </button>
          </div>
        </header>

        <div className="workspace-content">
          {apiError && (
            <div className="error-banner" role="alert">
              <AlertCircle size={16} />
              <span>{apiError}</span>
            </div>
          )}

          {/* Upload & Model Selector */}
          <TestUploadForm
            selectedDatasetId={selectedDatasetId}
            onDatasetChange={handleSelectDataset}
            onRunTraining={handleRunTraining}
            onRunPrediction={handleRunPrediction}
            onClearUploadedData={handleClearUploadedData}
            hasTrainedVersion={versions.length > 0}
            nextVersionLabel={nextVersionLabel}
            backendOnline={backendOnline}
            isLoading={isLoading}
          />

          {/* Version History & Comparison (v1, v2, ...) */}
          {versions.length > 0 && (
            <section className="card version-card" aria-label="Model Versions">
              <div className="card-header">
                <div>
                  <h3 className="card-title">
                    <Layers size={16} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                    Trained Dataset Versions ({versions.length})
                  </h3>
                  <p className="card-subtitle">
                    Click a version (<code>v1</code>, <code>v2</code>, ...) to inspect its
                    train/test accuracy, confusion matrix, and predictions.
                  </p>
                </div>
                <div className="version-tabs">
                  {versions.map((v) => (
                    <button
                      key={v.version}
                      type="button"
                      className={`version-pill ${activeVersion === v.version ? 'active' : ''}`}
                      onClick={() => handleSelectVersion(v)}
                    >
                      {v.version}
                    </button>
                  ))}
                </div>
              </div>

              <div className="table-wrap">
                <table className="predictions-table version-table">
                  <thead>
                    <tr>
                      <th>Version</th>
                      <th>Raw Dataset</th>
                      <th>Train / Test Rows</th>
                      <th>Train Accuracy</th>
                      <th>Test Accuracy</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1-Score</th>
                    </tr>
                  </thead>
                  <tbody>
                    {versions.map((v) => (
                      <tr
                        key={v.version}
                        className={activeVersion === v.version ? 'active-version-row' : ''}
                        onClick={() => handleSelectVersion(v)}
                        style={{ cursor: 'pointer' }}
                      >
                        <td>
                          <span className="badge badge-info">{v.version}</span>
                        </td>
                        <td className="mono">{v.raw_file}</td>
                        <td className="mono">
                          {(v.train_rows ?? 0).toLocaleString()} / {(v.test_rows ?? 0).toLocaleString()}
                        </td>
                        <td className="mono">
                          {typeof v.train_accuracy === 'number'
                            ? `${(v.train_accuracy * 100).toFixed(2)}%`
                            : 'N/A'}
                        </td>
                        <td className="mono">
                          {typeof v.metrics?.accuracy === 'number'
                            ? `${(v.metrics.accuracy * 100).toFixed(2)}%`
                            : 'N/A'}
                        </td>
                        <td className="mono">
                          {typeof v.metrics?.precision === 'number'
                            ? `${(v.metrics.precision * 100).toFixed(2)}%`
                            : 'N/A'}
                        </td>
                        <td className="mono">
                          {typeof v.metrics?.recall === 'number'
                            ? `${(v.metrics.recall * 100).toFixed(2)}%`
                            : 'N/A'}
                        </td>
                        <td className="mono">
                          {typeof v.metrics?.f1_score === 'number'
                            ? `${(v.metrics.f1_score * 100).toFixed(2)}%`
                            : 'N/A'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {/* Data Pipeline Strip */}
          <section id="pipeline-section" className="card pipeline-strip">
            <div className="pipeline-header">
              <span className="pipeline-title">Active Pipeline Architecture</span>
              <span className="pipeline-paradigm">{activeConfig.paradigm}</span>
            </div>
            <div className="pipeline-steps-grid">
              {activeConfig.pipelineSteps.map((step, idx) => (
                <div key={step.stage} className="pipeline-step-box">
                  <div className="step-index">0{idx + 1} • {step.stage}</div>
                  <div className="step-detail">{step.detail}</div>
                </div>
              ))}
            </div>
          </section>

          {!result ? (
            <section className="card empty-metrics-card" aria-label="No Dataset Uploaded">
              <h3 className="card-title">No Dataset Available</h3>
              <p className="card-subtitle" style={{ marginTop: 6 }}>
                Upload a raw <code>.csv</code> dataset above and click{' '}
                <strong>Split &amp; Train Model (v1)</strong> to run training and view metrics.
              </p>
            </section>
          ) : (
            <>
              {/* Large Train vs. Test Accuracy Banner */}
              <section className="accuracy-hero-grid" aria-label="Train and Test Accuracy">
                <div className="accuracy-hero-card train">
                  <div className="accuracy-hero-label">Train Accuracy</div>
                  <div className="accuracy-hero-value">
                    {typeof result?.train_accuracy === 'number'
                      ? `${(result.train_accuracy * 100).toFixed(2)}%`
                      : 'N/A'}
                  </div>
                  <div className="accuracy-hero-bar">
                    <div
                      className="accuracy-hero-fill train"
                      style={{
                        width: `${
                          typeof result?.train_accuracy === 'number'
                            ? Math.min(100, result.train_accuracy * 100)
                            : 0
                        }%`,
                      }}
                    />
                  </div>
                  <div className="accuracy-hero-meta">
                    Fitted on training split • {activeConfig.modelName}
                  </div>
                </div>

                <div className="accuracy-hero-card test">
                  <div className="accuracy-hero-label">Test Accuracy</div>
                  <div className="accuracy-hero-value">
                    {typeof result?.metrics?.accuracy === 'number'
                      ? `${(result.metrics.accuracy * 100).toFixed(2)}%`
                      : 'N/A'}
                  </div>
                  <div className="accuracy-hero-bar">
                    <div
                      className="accuracy-hero-fill test"
                      style={{
                        width: `${
                          typeof result?.metrics?.accuracy === 'number'
                            ? Math.min(100, result.metrics.accuracy * 100)
                            : 0
                        }%`,
                      }}
                    />
                  </div>
                  <div className="accuracy-hero-meta">
                    {result?.dataset_name === 'loan_data_supervised' &&
                    result?.metrics_source === 'saved_training_benchmark' ? (
                      <>
                        Saved model test benchmark (no <code>approved_status</code> in{' '}
                        <code>{result?.evaluated_file}</code>)
                      </>
                    ) : (
                      <>
                        Evaluated test split: <code>{result?.evaluated_file}</code>
                      </>
                    )}
                  </div>
                </div>
              </section>

              {/* Top 3 KPI Summary Cards */}
              <KpiSummaryCards result={result} />

              {/* Live Prediction Summary computed directly from uploaded CSV (Decision Tree only) */}
              {result?.dataset_name === 'loan_data_supervised' && (
                <PredictionSummaryCard
                  summary={result?.prediction_summary}
                  evaluatedFile={result?.evaluated_file}
                />
              )}

              {/* Evaluation Metrics & Matrix / Cluster Charts */}
              <section id="metrics-section">
                {result?.task_type === 'clustering' ? (
                  <>
                    <ClusterChart result={result} />
                    {result?.metrics && (
                      <div className="analytics-two-col" style={{ marginTop: '20px' }}>
                        <MetricsGrid metrics={result.metrics} />
                        <ConfusionMatrix
                          matrix={result.confusion_matrix}
                          datasetId={result.dataset_name}
                        />
                      </div>
                    )}
                  </>
                ) : (
                  <div className="analytics-two-col">
                    <MetricsGrid metrics={result?.metrics} />
                    <ConfusionMatrix
                      matrix={result?.confusion_matrix}
                      datasetId={result?.dataset_name}
                    />
                  </div>
                )}
              </section>

              {/* Row-Level Prediction Inspection & CSV Export */}
              <section id="predictions-section" className="card">
            <div className="card-header">
              <div>
                <h3 className="card-title">Row-Level Prediction Inspection</h3>
                <p className="card-subtitle">
                  Sampled test records from <code>{result?.evaluated_file}</code>
                </p>
              </div>
              <button
                type="button"
                className="secondary-btn"
                onClick={handleExportCsv}
              >
                <Download size={15} />
                <span>Export Predictions CSV</span>
              </button>
            </div>

            <div className="table-wrap">
              <table className="predictions-table">
                <thead>
                  <tr>
                    <th>Row ID</th>
                    {result?.task_type === 'clustering' ? (
                      <>
                        <th>Home Ownership</th>
                        <th>Loan Amount</th>
                        <th>Installment Flag</th>
                        <th>Assigned Cluster</th>
                      </>
                    ) : (
                      <>
                        <th>Amount</th>
                        <th>Actual</th>
                        <th>Predicted</th>
                        <th>Classification</th>
                      </>
                    )}
                    <th>Confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {paginatedRows.map((row) => (
                    <tr key={row.row_id}>
                      <td className="mono">#{row.row_id}</td>
                      {result?.task_type === 'clustering' ? (
                        <>
                          <td>{row.home_ownership}</td>
                          <td className="mono">{row.amount}</td>
                          <td>
                            <span
                              className={`flag-pill ${
                                row.flag === '2yr Pending' ? 'warn' : 'ok'
                              }`}
                            >
                              {row.flag}
                            </span>
                          </td>
                          <td>
                            <span className="badge badge-info">{row.label}</span>
                          </td>
                        </>
                      ) : (
                        <>
                          <td className="mono">{row.amount}</td>
                          <td className="mono">
                            {result?.dataset_name === 'loan_data_supervised'
                              ? (row.actual ?? 'N/A')
                              : row.actual}
                          </td>
                          <td className="mono">{row.predicted}</td>
                          <td>
                            <span className={`badge ${getBadgeClass(row.label)}`}>
                              <CheckCircle2 size={12} />
                              {row.label}
                            </span>
                          </td>
                        </>
                      )}
                      <td className="mono">{(row.confidence * 100).toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="pagination-bar">
              <span className="pagination-info">
                Showing {(page - 1) * ROWS_PER_PAGE + 1}–
                {Math.min(page * ROWS_PER_PAGE, predictions.length)} of{' '}
                {predictions.length} preview rows
              </span>
              <div className="pagination-controls">
                <button
                  type="button"
                  className="page-btn"
                  disabled={page === 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                >
                  <ChevronLeft size={16} />
                  <span>Prev</span>
                </button>
                <span className="page-indicator">
                  Page {page} of {totalPages}
                </span>
                <button
                  type="button"
                  className="page-btn"
                  disabled={page === totalPages}
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                >
                  <span>Next</span>
                  <ChevronRight size={16} />
                </button>
              </div>
            </div>
          </section>
            </>
          )}
        </div>
      </main>
    </div>
  );
}
