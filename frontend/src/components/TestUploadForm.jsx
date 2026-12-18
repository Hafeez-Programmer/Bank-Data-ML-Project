import React, { useRef, useState } from 'react';
import { UploadCloud, FileSpreadsheet, Play, Loader2, X, Trash2, PlusCircle, Sparkles } from 'lucide-react';
import { DATASET_CONFIGS } from '../api/mlApiClient';

export default function TestUploadForm({
  selectedDatasetId,
  onDatasetChange,
  onRunTraining,
  onRunPrediction,
  onClearUploadedData,
  hasTrainedVersion,
  nextVersionLabel,
  backendOnline,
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
      setFileError('Invalid file type. Please upload a .csv dataset.');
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

  const handleClearFile = (e) => {
    if (e) e.stopPropagation();
    setSelectedFile(null);
    setFileError('');
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    if (onClearUploadedData) {
      onClearUploadedData();
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!selectedFile) {
      setFileError('Please select or drop a raw .csv dataset file before training.');
      return;
    }
    setFileError('');
    const ok = await onRunTraining(selectedDatasetId, selectedFile);
    if (ok) {
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handlePredictOnly = async () => {
    if (!selectedFile) {
      setFileError('Please select or drop a .csv file before running prediction.');
      return;
    }
    if (!onRunPrediction) return;
    setFileError('');
    const ok = await onRunPrediction(selectedDatasetId, selectedFile);
    if (ok) {
      setSelectedFile(null);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  return (
    <section className="card upload-card">
      <div className="card-header">
        <div>
          <h2 className="card-title">
            {hasTrainedVersion
              ? `Upload Next Dataset Part (${nextVersionLabel}) & Retrain`
              : 'Raw Dataset Upload, Auto-Split & Model Training'}
          </h2>
          <p className="card-subtitle">
            Upload a raw <code>.csv</code> dataset (saved to <code>data/raw/</code>). The backend
            automatically splits 80/20 into <code>data/train/</code> &amp; <code>data/test/</code>,
            trains the selected model, and records version <strong>{nextVersionLabel}</strong>.
          </p>
        </div>
        <span className={`status-tag ${backendOnline ? 'online' : 'offline'}`}>
          {backendOnline ? 'FastAPI Live Pipeline' : 'Backend Offline'}
        </span>
      </div>

      <form onSubmit={handleSubmit} className="upload-form-grid">
        <div className="form-controls-col">
          <div className="form-field">
            <label htmlFor="dataset-select" className="field-label">
              Target Dataset &amp; Model
            </label>
            <select
              id="dataset-select"
              className="select-input"
              value={selectedDatasetId}
              onChange={(e) => {
                onDatasetChange(e.target.value);
                setFileError('');
                setSelectedFile(null);
                if (fileInputRef.current) fileInputRef.current.value = '';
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
            <span className="field-label">Select Model to Apply</span>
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
                      onChange={() => {
                        onDatasetChange(ds.id);
                        setSelectedFile(null);
                        if (fileInputRef.current) fileInputRef.current.value = '';
                      }}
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
            {hasTrainedVersion
              ? `Upload Another Dataset for ${activeConfig.shortLabel} (${nextVersionLabel})`
              : `Raw CSV Dataset for ${activeConfig.shortLabel} (${nextVersionLabel})`}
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
                    {(selectedFile.size / 1024).toFixed(1)} KB • Ready to save to{' '}
                    <code>data/raw/</code>, split &amp; train ({nextVersionLabel})
                  </div>
                </div>
                <button
                  type="button"
                  className="clear-file-btn"
                  title="Remove file"
                  onClick={handleClearFile}
                >
                  <X size={16} />
                </button>
              </div>
            ) : (
              <div className="dropzone-placeholder">
                {hasTrainedVersion ? (
                  <PlusCircle size={28} className="upload-icon" />
                ) : (
                  <UploadCloud size={28} className="upload-icon" />
                )}
                <div className="dropzone-text">
                  <strong>Click to browse</strong> or drag &amp; drop a raw <code>.csv</code> file
                </div>
                <div className="dropzone-hint">
                  {hasTrainedVersion
                    ? `Upload the next part of the ${activeConfig.shortLabel} dataset to create ${nextVersionLabel}`
                    : `Auto-splits into data/train/ & data/test/ and trains ${activeConfig.modelName}`}
                </div>
              </div>
            )}
          </div>

          {fileError && <p className="form-error">{fileError}</p>}

          <div className="submit-row">
            {selectedFile && (
              <button
                type="button"
                className="delete-data-btn"
                disabled={isLoading}
                onClick={handleClearFile}
              >
                <Trash2 size={16} />
                <span>Delete Selected File</span>
              </button>
            )}
            {selectedDatasetId === 'loan_data_supervised' && (
              <button
                type="button"
                className="secondary-btn"
                disabled={isLoading}
                onClick={handlePredictOnly}
                title="Run inference with the already-trained Decision Tree model (no approved_status column required)"
              >
                <Sparkles size={16} />
                <span>Predict Only (Saved Model)</span>
              </button>
            )}
            <button
              type="submit"
              className="primary-btn"
              disabled={isLoading}
            >
              {isLoading ? (
                <>
                  <Loader2 size={16} className="spin" />
                  <span>Splitting &amp; Training ({nextVersionLabel})...</span>
                </>
              ) : (
                <>
                  <Play size={16} />
                  <span>
                    {hasTrainedVersion
                      ? `Upload & Train ${nextVersionLabel}`
                      : `Split & Train Model (${nextVersionLabel})`}
                  </span>
                </>
              )}
            </button>
          </div>
        </div>
      </form>
    </section>
  );
}
