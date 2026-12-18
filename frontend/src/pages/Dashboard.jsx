import React, { useEffect, useState } from 'react';
import { Download, ChevronLeft, ChevronRight, CheckCircle2, Info, AlertCircle, Layers, RotateCcw, Database } from 'lucide-react';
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
  fetchDatasetHistory,
  fetchDatasetVersions,
  fetchRunTestRecords,
  getRunTestCsvDownloadUrl,
  getUploadedFileDownloadUrl,
  resetDashboardAndDatasets,
  runModelEvaluation,
  trainFromRawDataset,
} from '../api/mlApiClient';

const ROWS_PER_PAGE = 5;
const DB_RECORDS_PER_PAGE = 10;

export default function Dashboard() {
  const [selectedDatasetId, setSelectedDatasetId] = useState('loan_data_unsupervised');
  const [activeSection, setActiveSection] = useState('eval-accuracy');
  const [versions, setVersions] = useState([]);
  const [savedRuns, setSavedRuns] = useState([]);
  const [activeVersion, setActiveVersion] = useState(null);
  const [activeRunId, setActiveRunId] = useState(null);
  const [result, setResult] = useState(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [apiError, setApiError] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [page, setPage] = useState(1);
  const [dbRecordsPage, setDbRecordsPage] = useState(1);
  const [dbRecordsState, setDbRecordsState] = useState({ total: 0, records: [] });
  const [dbRecordsLoading, setDbRecordsLoading] = useState(false);

  const loadDbTestRecords = async (runId, targetPage = 1) => {
    if (!runId) {
      setDbRecordsState({ total: 0, records: [] });
      return;
    }
    setDbRecordsLoading(true);
    try {
      const data = await fetchRunTestRecords(runId, targetPage, DB_RECORDS_PER_PAGE);
      setDbRecordsState({
        total: data?.total || 0,
        records: data?.records || [],
      });
    } catch {
      setDbRecordsState({ total: 0, records: [] });
    } finally {
      setDbRecordsLoading(false);
    }
  };

  useEffect(() => {
    setDbRecordsPage(1);
    if (activeRunId) {
      loadDbTestRecords(activeRunId, 1);
    } else {
      setDbRecordsState({ total: 0, records: [] });
    }
  }, [activeRunId]);

  const loadVersionsForDataset = async (datasetId) => {
    try {
      const [verData, histData] = await Promise.all([
        fetchDatasetVersions(datasetId),
        fetchDatasetHistory(datasetId).catch(() => ({ runs: [] })),
      ]);
      const list = verData?.versions || [];
      const runs = histData?.runs || [];
      setVersions(list);
      setSavedRuns(runs);
      if (runs.length > 0) {
        const latestRun = runs[0];
        setActiveRunId(latestRun.run_id ?? null);
        setActiveVersion(latestRun.version ?? null);
        setResult(latestRun);
      } else if (list.length > 0) {
        const latest = list[list.length - 1];
        setActiveVersion(latest.version);
        setActiveRunId(latest.run_id ?? null);
        setResult(latest);
      } else {
        setActiveVersion(null);
        setActiveRunId(null);
        setResult(null);
      }
    } catch {
      setVersions([]);
      setSavedRuns([]);
      setActiveVersion(null);
      setActiveRunId(null);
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
      setActiveRunId(res.run_id ?? null);
      setResult(res);
      setBackendOnline(true);
      fetchDatasetHistory(datasetId)
        .then((hist) => setSavedRuns(hist?.runs || []))
        .catch(() => {});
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
      setActiveRunId(res.run_id ?? null);
      setResult(res);
      setBackendOnline(true);
      fetchDatasetHistory(datasetId)
        .then((hist) => setSavedRuns(hist?.runs || []))
        .catch(() => {});
      return true;
    } catch (err) {
      setApiError(err.message || 'Failed to run prediction on uploaded CSV.');
      return false;
    } finally {
      setIsLoading(false);
    }
  };

  const handleSelectVersion = (verObj) => {
    setActiveVersion(verObj.version ?? null);
    setActiveRunId(verObj.run_id ?? null);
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
      setSavedRuns([]);
      setActiveVersion(null);
      setActiveRunId(null);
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

  const dbTotalPages = Math.max(1, Math.ceil((dbRecordsState.total || 0) / DB_RECORDS_PER_PAGE));
  const dbFeatureColumns =
    dbRecordsState.records.length > 0
      ? Object.keys(dbRecordsState.records[0].row_data || {}).slice(0, 6)
      : [];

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

          {/* SQLite Saved History (Uploaded CSVs, Accuracy & Confusion Matrix) */}
          {savedRuns.length > 0 && (
            <section className="card version-card" aria-label="Saved Database Runs">
              <div className="card-header">
                <div>
                  <h3 className="card-title">
                    <Database size={16} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                    SQLite Saved CSVs &amp; Evaluation History ({savedRuns.length})
                  </h3>
                  <p className="card-subtitle">
                    Every uploaded CSV, accuracy score, and confusion matrix is stored in SQLite.
                    Click any row to inspect it or download the saved CSV.
                  </p>
                </div>
              </div>

              <div className="table-wrap">
                <table className="predictions-table version-table">
                  <thead>
                    <tr>
                      <th>Run</th>
                      <th>Type</th>
                      <th>Uploaded CSV</th>
                      <th>Rows</th>
                      <th>Accuracy</th>
                      <th>Confusion Matrix (TP/FP/FN/TN)</th>
                      <th>Saved At</th>
                      <th>CSV File</th>
                    </tr>
                  </thead>
                  <tbody>
                    {savedRuns.map((run) => (
                      <tr
                        key={run.run_id || `${run.version}-${run.timestamp}`}
                        className={activeRunId === run.run_id ? 'active-version-row' : ''}
                        onClick={() => handleSelectVersion(run)}
                        style={{ cursor: 'pointer' }}
                      >
                        <td className="mono">#{run.run_id ?? '-'}</td>
                        <td>
                          <span className={`badge ${run.run_type === 'train' ? 'badge-info' : 'badge-success'}`}>
                            {run.run_type === 'train' ? `Train (${run.version})` : 'Predict'}
                          </span>
                        </td>
                        <td className="mono">{run.original_filename || run.evaluated_file}</td>
                        <td className="mono">
                          {(run.summary?.total_test_records ?? 0).toLocaleString()}
                        </td>
                        <td className="mono">
                          {typeof run.metrics?.accuracy === 'number'
                            ? `${(run.metrics.accuracy * 100).toFixed(2)}%`
                            : 'N/A'}
                        </td>
                        <td className="mono">
                          {run.confusion_matrix
                            ? `${run.confusion_matrix.tp} / ${run.confusion_matrix.fp} / ${run.confusion_matrix.fn} / ${run.confusion_matrix.tn}`
                            : 'N/A'}
                        </td>
                        <td className="mono">
                          {run.timestamp ? new Date(run.timestamp).toLocaleString() : 'N/A'}
                        </td>
                        <td onClick={(e) => e.stopPropagation()}>
                          {run.file_id ? (
                            <a
                              href={getUploadedFileDownloadUrl(run.file_id)}
                              className="secondary-btn"
                              style={{ padding: '4px 10px', fontSize: '12px', textDecoration: 'none' }}
                            >
                              <Download size={13} />
                              <span>CSV</span>
                            </a>
                          ) : (
                            '—'
                          )}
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

              {/* Individual Test Rows Stored in SQLite (test_records table) */}
              {activeRunId && dbRecordsState.total > 0 && (
                <section className="card" aria-label="SQLite Test Records">
                  <div className="card-header">
                    <div>
                      <h3 className="card-title">
                        <Database size={16} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                        SQLite Saved Test Data ({dbRecordsState.total.toLocaleString()} rows)
                      </h3>
                      <p className="card-subtitle">
                        Individual test rows &amp; predictions stored in the{' '}
                        <code>test_records</code> SQLite table for Run #{activeRunId}.
                      </p>
                    </div>
                    <a
                      href={getRunTestCsvDownloadUrl(activeRunId)}
                      className="secondary-btn"
                      style={{ textDecoration: 'none' }}
                    >
                      <Download size={15} />
                      <span>Download All Test Rows CSV</span>
                    </a>
                  </div>

                  <div className="table-wrap">
                    <table className="predictions-table">
                      <thead>
                        <tr>
                          <th>Row #</th>
                          <th>Actual</th>
                          <th>Predicted</th>
                          <th>Label</th>
                          <th>Confidence</th>
                          {dbFeatureColumns.map((col) => (
                            <th key={col}>{col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {dbRecordsLoading ? (
                          <tr>
                            <td colSpan={5 + dbFeatureColumns.length} className="mono">
                              Loading test rows from SQLite...
                            </td>
                          </tr>
                        ) : (
                          dbRecordsState.records.map((rec) => (
                            <tr key={rec.id || rec.row_number}>
                              <td className="mono">#{rec.row_number}</td>
                              <td className="mono">{rec.actual ?? 'N/A'}</td>
                              <td className="mono">{rec.predicted}</td>
                              <td>
                                <span className={`badge ${getBadgeClass(rec.predicted_label)}`}>
                                  {rec.predicted_label}
                                </span>
                              </td>
                              <td className="mono">{(rec.confidence * 100).toFixed(1)}%</td>
                              {dbFeatureColumns.map((col) => {
                                const val = rec.row_data?.[col];
                                return (
                                  <td key={col} className="mono">
                                    {val === null || val === undefined ? '—' : String(val)}
                                  </td>
                                );
                              })}
                            </tr>
                          ))
                        )}
                      </tbody>
                    </table>
                  </div>

                  <div className="pagination-bar">
                    <span className="pagination-info">
                      Showing {(dbRecordsPage - 1) * DB_RECORDS_PER_PAGE + 1}–
                      {Math.min(dbRecordsPage * DB_RECORDS_PER_PAGE, dbRecordsState.total)} of{' '}
                      {dbRecordsState.total.toLocaleString()} SQLite test rows
                    </span>
                    <div className="pagination-controls">
                      <button
                        type="button"
                        className="page-btn"
                        disabled={dbRecordsPage === 1 || dbRecordsLoading}
                        onClick={() => {
                          const nextPage = Math.max(1, dbRecordsPage - 1);
                          setDbRecordsPage(nextPage);
                          loadDbTestRecords(activeRunId, nextPage);
                        }}
                      >
                        <ChevronLeft size={16} />
                        <span>Prev</span>
                      </button>
                      <span className="page-indicator">
                        Page {dbRecordsPage} of {dbTotalPages}
                      </span>
                      <button
                        type="button"
                        className="page-btn"
                        disabled={dbRecordsPage === dbTotalPages || dbRecordsLoading}
                        onClick={() => {
                          const nextPage = Math.min(dbTotalPages, dbRecordsPage + 1);
                          setDbRecordsPage(nextPage);
                          loadDbTestRecords(activeRunId, nextPage);
                        }}
                      >
                        <span>Next</span>
                        <ChevronRight size={16} />
                      </button>
                    </div>
                  </div>
                </section>
              )}
            </>
          )}
        </div>
      </main>
    </div>
  );
}
