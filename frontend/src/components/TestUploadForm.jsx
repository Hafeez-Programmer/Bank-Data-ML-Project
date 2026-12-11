import React, { useRef, useState } from 'react';
import { UploadCloud, FileSpreadsheet, Play, Loader2, X } from 'lucide-react';
import { DATASET_CONFIGS } from '../api/mlApiClient';

export default function TestUploadForm({
  selectedDatasetId,
  onDatasetChange,
  onRunEvaluation,
  isLoading,
}) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [fileError, setFileError] = useState('');
  const fileInputRef = useRef(null);

  const activeConfig =
    DATASET_CONFIGS.find((d) => d.id === selectedDatasetId) || DATASET_CONFIGS[0];

  const handleFileValidation = (file) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.csv')) {
      setFileError('Invalid file type. Please upload a .csv test dataset.');
      return;
    }
    setFileError('');
    setSelectedFile(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    handleFileValidation(file);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    onRunEvaluation(selectedDatasetId, selectedFile);
  };

  return (
    <section className="card upload-card">
      <div className="card-header">
        <div>
          <h2 className="card-title">Test Dataset Upload &amp; Model Evaluation</h2>
          <p className="card-subtitle">
            Select a target dataset, confirm the pipeline model, and optionally drop a{' '}
            <code>*_test.csv</code> file to simulate evaluation.
          </p>
        </div>
        <span className="status-tag">Mock Inference Ready</span>
      </div>

      <form onSubmit={handleSubmit} className="upload-form-grid">
        <div className="form-controls-col">
          <div className="form-field">
            <label htmlFor="dataset-select" className="field-label">
              Target Dataset
            </label>
            <select
              id="dataset-select"
              className="select-input"
              value={selectedDatasetId}
              onChange={(e) => {
                onDatasetChange(e.target.value);
                setFileError('');
              }}
            >
              {DATASET_CONFIGS.map((ds) => (
                <option key={ds.id} value={ds.id}>
                  {ds.id} — {ds.label}
                </option>
              ))}
            </select>
          </div>

          <div className="form-field">
            <span className="field-label">Active Model Pipeline</span>
            <div className="radio-group" role="radiogroup" aria-label="Active Model">
              {DATASET_CONFIGS.map((ds) => {
                const checked = ds.id === selectedDatasetId;
                return (
                  <label
                    key={ds.id}
                    className={`radio-option ${checked ? 'selected' : ''}`}
                  >
                    <input
                      type="radio"
                      name="active-model"
                      value={ds.id}
                      checked={checked}
                      onChange={() => onDatasetChange(ds.id)}
                    />
                    <div className="radio-content">
                      <span className="radio-title">{ds.modelName}</span>
                      <span className="radio-meta">{ds.paradigm}</span>
                    </div>
                  </label>
                );
              })}
            </div>
          </div>
        </div>

        <div className="form-dropzone-col">
          <span className="field-label">
            Test CSV File (<code>{activeConfig.expectedTestFile}</code>)
          </span>

          <div
            className={`dropzone ${isDragging ? 'dragging' : ''} ${
              selectedFile ? 'has-file' : ''
            }`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv"
              className="hidden-file-input"
              onChange={(e) => handleFileValidation(e.target.files?.[0])}
            />

            {selectedFile ? (
              <div className="selected-file-box">
                <FileSpreadsheet size={28} className="file-icon" />
                <div className="file-details">
                  <div className="file-name">{selectedFile.name}</div>
                  <div className="file-size">
                    {(selectedFile.size / 1024).toFixed(1)} KB • Ready for evaluation
                  </div>
                </div>
                <button
                  type="button"
                  className="clear-file-btn"
                  title="Remove file"
                  onClick={(e) => {
                    e.stopPropagation();
                    setSelectedFile(null);
                    if (fileInputRef.current) fileInputRef.current.value = '';
                  }}
                >
                  <X size={16} />
                </button>
              </div>
            ) : (
              <div className="dropzone-placeholder">
                <UploadCloud size={28} className="upload-icon" />
                <div className="dropzone-text">
                  <strong>Click to browse</strong> or drag &amp; drop a <code>.csv</code> file
                </div>
                <div className="dropzone-hint">
                  Or click &ldquo;Run Model Evaluation&rdquo; directly to preview with built-in dummy{' '}
                  <code>{activeConfig.expectedTestFile}</code> data
                </div>
              </div>
            )}
          </div>

          {fileError && <p className="form-error">{fileError}</p>}

          <div className="submit-row">
            <button
              type="submit"
              className="primary-btn"
              disabled={isLoading}
            >
              {isLoading ? (
                <>
                  <Loader2 size={16} className="spin" />
                  <span>Running Evaluation...</span>
                </>
              ) : (
                <>
                  <Play size={16} />
                  <span>Run Model Evaluation</span>
                </>
              )}
            </button>
          </div>
        </div>
      </form>
    </section>
  );
}
