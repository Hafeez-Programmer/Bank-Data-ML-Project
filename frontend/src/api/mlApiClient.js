/**
 * ML Inference Client connected to the FastAPI backend.
 * Keeps fallback preview payloads when no test CSV has been uploaded yet.
 */

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';

export const DATASET_CONFIGS = [
  {
    id: 'credit_card_fraud_detection',
    label: 'Credit Card Fraud Detection',
    shortLabel: 'Fraud Detection',
    modelKey: 'fraud-cnn',
    endpoint: '/api/v1/predict/fraud-cnn',
    modelName: '1D-CNN (PyTorch Fraud Detector)',
    paradigm: 'Supervised Classification (Imbalanced Binary)',
    expectedTestFile: 'credit_card_fraud_test.csv',
    description:
      'Detects fraudulent (1) vs. legitimate (0) transactions using behavioral feature engineering + 1D-CNN.',
    pipelineSteps: [
      { stage: 'Dataset', detail: 'credit_card_fraud_detection_train_for_CNN.csv / test.csv' },
      { stage: 'Cleaning', detail: 'Customer behavioral velocity & cross-country features' },
      { stage: 'Transformation', detail: 'StandardScaler + OneHotEncoder -> Fraud1DCNN' },
    ],
  },
  {
    id: 'loan_data_unsupervised',
    label: 'Loan Data Unsupervised',
    shortLabel: 'Loan Clustering',
    modelKey: 'loan-clustering',
    endpoint: '/api/v1/predict/loan-clustering',
    modelName: 'K-Means Clustering (2 Clusters)',
    paradigm: 'Unsupervised Segmentation',
    expectedTestFile: 'loan_unsupervised_test.csv',
    description:
      'Segments borrowers into 2 clusters: General Home Ownership (RENT/OWN/Paid) vs. Mortgage with 2 Pending Installments.',
    pipelineSteps: [
      { stage: 'Dataset', detail: 'loan_data_unsupervised_train_for_cluster.csv / test.csv' },
      { stage: 'Cleaning', detail: 'Drop empty rows/columns & parse numeric loan terms' },
      { stage: 'Transformation', detail: 'OneHotEncoder (home_ownership) + StandardScaler + KMeans(k=2)' },
    ],
  },
  {
    id: 'loan_data_supervised',
    label: 'Loan Data Supervised',
    shortLabel: 'Loan Approval',
    modelKey: 'loan-supervised',
    endpoint: '/api/v1/predict/loan-supervised',
    modelName: 'Decision Tree Classifier',
    paradigm: 'Supervised Binary Classification',
    expectedTestFile: 'loan_supervised_test.csv',
    description:
      'Predicts Approved (1) vs. Non-Approved (0) loan applications conditioned on employment length, income, and loan terms.',
    pipelineSteps: [
      { stage: 'Dataset', detail: 'loan_data_supervised_approved_train_for_DT.csv / test.csv' },
      { stage: 'Cleaning', detail: 'Impute employment length & income; parse term months' },
      { stage: 'Transformation', detail: 'OneHotEncoder + DecisionTreeClassifier fit' },
    ],
  },
];

export const DUMMY_RESPONSES = {
  credit_card_fraud_detection: {
    dataset_name: 'credit_card_fraud_detection',
    model_used: '1D-CNN (PyTorch Fraud Detector)',
    task_type: 'classification',
    train_accuracy: null,
    summary: {
      total_test_records: 56962,
      feature_count: 30,
      processing_time_ms: 142,
    },
    metrics: {
      accuracy: 0.9994,
      precision: 0.9167,
      recall: 0.7857,
      specificity: 0.9998,
      f1_score: 0.8462,
    },
    confusion_matrix: {
      tp: 77,
      fp: 7,
      fn: 21,
      tn: 56857,
    },
    predictions_preview: [
      { row_id: 1, actual: 0, predicted: 0, label: 'Legitimate', confidence: 1.0, amount: '$149.62' },
      { row_id: 2, actual: 1, predicted: 1, label: 'Fraud', confidence: 0.8, amount: '$529.00' },
      { row_id: 3, actual: 0, predicted: 0, label: 'Legitimate', confidence: 1.0, amount: '$2.69' },
      { row_id: 4, actual: 0, predicted: 0, label: 'Legitimate', confidence: 0.98, amount: '$378.66' },
      { row_id: 5, actual: 1, predicted: 1, label: 'Fraud', confidence: 0.94, amount: '$1,240.50' },
      { row_id: 6, actual: 0, predicted: 0, label: 'Legitimate', confidence: 1.0, amount: '$69.99' },
      { row_id: 7, actual: 1, predicted: 0, label: 'Legitimate', confidence: 0.62, amount: '$89.00' },
      { row_id: 8, actual: 0, predicted: 0, label: 'Legitimate', confidence: 1.0, amount: '$12.50' },
      { row_id: 9, actual: 1, predicted: 1, label: 'Fraud', confidence: 0.88, amount: '$766.36' },
      { row_id: 10, actual: 0, predicted: 0, label: 'Legitimate', confidence: 0.99, amount: '$40.80' },
      { row_id: 11, actual: 0, predicted: 1, label: 'Fraud', confidence: 0.56, amount: '$2,100.00' },
      { row_id: 12, actual: 0, predicted: 0, label: 'Legitimate', confidence: 1.0, amount: '$93.20' },
    ],
  },

  loan_data_unsupervised: {
    dataset_name: 'loan_data_unsupervised',
    model_used: 'K-Means Clustering (2 Clusters)',
    task_type: 'clustering',
    train_accuracy: 0.7391,
    metrics: {
      accuracy: 0.7391,
      precision: 0.1889,
      recall: 0.6041,
      specificity: 0.7521,
      f1_score: 0.2877,
    },
    confusion_matrix: {
      tp: 47421,
      fp: 203683,
      fn: 31082,
      tn: 617812,
    },
    summary: {
      total_test_records: 4820,
      feature_count: 14,
      processing_time_ms: 88,
    },
    silhouette_score: 0.642,
    flagged_pending_installments_2yr: 614,
    cluster_counts: [
      {
        cluster: 'Cluster 0',
        label: 'Prime Mortgage Holders',
        count: 1940,
        percentage: 40.2,
        avg_loan_amount: 21450,
        pending_2yr_flags: 112,
        color: '#2563eb',
      },
      {
        cluster: 'Cluster 1',
        label: 'Mid-Tier Renters',
        count: 1865,
        percentage: 38.7,
        avg_loan_amount: 12800,
        pending_2yr_flags: 348,
        color: '#0d9488',
      },
      {
        cluster: 'Cluster 2',
        label: 'Direct Property Owners',
        count: 1015,
        percentage: 21.1,
        avg_loan_amount: 16320,
        pending_2yr_flags: 154,
        color: '#6366f1',
      },
    ],
    segment_profiles: [
      { ownership: 'MORTGAGE', cluster0: 1580, cluster1: 210, cluster2: 145 },
      { ownership: 'RENT', cluster0: 215, cluster1: 1490, cluster2: 110 },
      { ownership: 'OWN', cluster0: 145, cluster1: 165, cluster2: 760 },
    ],
    predictions_preview: [
      { row_id: 1, actual: null, predicted: 0, label: 'Cluster 0', confidence: 0.91, home_ownership: 'MORTGAGE', amount: '$24,000', flag: 'Normal' },
      { row_id: 2, actual: null, predicted: 1, label: 'Cluster 1', confidence: 0.87, home_ownership: 'RENT', amount: '$11,500', flag: '2yr Pending' },
      { row_id: 3, actual: null, predicted: 2, label: 'Cluster 2', confidence: 0.93, home_ownership: 'OWN', amount: '$15,000', flag: 'Normal' },
      { row_id: 4, actual: null, predicted: 1, label: 'Cluster 1', confidence: 0.82, home_ownership: 'RENT', amount: '$9,800', flag: '2yr Pending' },
      { row_id: 5, actual: null, predicted: 0, label: 'Cluster 0', confidence: 0.95, home_ownership: 'MORTGAGE', amount: '$28,500', flag: 'Normal' },
      { row_id: 6, actual: null, predicted: 2, label: 'Cluster 2', confidence: 0.89, home_ownership: 'OWN', amount: '$18,200', flag: 'Normal' },
      { row_id: 7, actual: null, predicted: 1, label: 'Cluster 1', confidence: 0.79, home_ownership: 'RENT', amount: '$14,000', flag: 'Normal' },
      { row_id: 8, actual: null, predicted: 0, label: 'Cluster 0', confidence: 0.90, home_ownership: 'MORTGAGE', amount: '$19,750', flag: '2yr Pending' },
      { row_id: 9, actual: null, predicted: 2, label: 'Cluster 2', confidence: 0.94, home_ownership: 'OWN', amount: '$16,000', flag: 'Normal' },
      { row_id: 10, actual: null, predicted: 1, label: 'Cluster 1', confidence: 0.85, home_ownership: 'RENT', amount: '$10,400', flag: '2yr Pending' },
    ],
  },

  loan_data_supervised: {
    dataset_name: 'loan_data_supervised',
    model_used: 'Decision Tree Classifier',
    task_type: 'classification',
    train_accuracy: 0.9906,
    summary: {
      total_test_records: 1960,
      feature_count: 12,
      processing_time_ms: 64,
    },
    metrics: {
      accuracy: 0.8944,
      precision: 0.912,
      recall: 0.9285,
      specificity: 0.824,
      f1_score: 0.9202,
    },
    confusion_matrix: {
      tp: 1208,
      fp: 116,
      fn: 93,
      tn: 543,
    },
    predictions_preview: [
      { row_id: 1, actual: 1, predicted: 1, label: 'Approved', confidence: 0.96, amount: '$18,500' },
      { row_id: 2, actual: 0, predicted: 0, label: 'Non-Approved', confidence: 0.91, amount: '$32,000' },
      { row_id: 3, actual: 1, predicted: 1, label: 'Approved', confidence: 0.94, amount: '$12,000' },
      { row_id: 4, actual: 1, predicted: 0, label: 'Non-Approved', confidence: 0.58, amount: '$27,400' },
      { row_id: 5, actual: 0, predicted: 0, label: 'Non-Approved', confidence: 0.89, amount: '$8,500' },
      { row_id: 6, actual: 1, predicted: 1, label: 'Approved', confidence: 0.97, amount: '$15,000' },
      { row_id: 7, actual: 0, predicted: 1, label: 'Approved', confidence: 0.61, amount: '$21,000' },
      { row_id: 8, actual: 1, predicted: 1, label: 'Approved', confidence: 0.92, amount: '$14,200' },
      { row_id: 9, actual: 0, predicted: 0, label: 'Non-Approved', confidence: 0.95, amount: '$40,000' },
      { row_id: 10, actual: 1, predicted: 1, label: 'Approved', confidence: 0.88, amount: '$9,600' },
    ],
  },
};

/**
 * Check FastAPI backend health and loaded model list.
 */
export async function checkBackendHealth() {
  const res = await fetch(`${API_BASE_URL}/api/v1/health`);
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return res.json();
}

/**
 * Upload a raw CSV dataset to data/raw/, auto-split into train/test, train the selected model,
 * and return the versioned (v1, v2, ...) evaluation payload.
 */
export async function trainFromRawDataset(datasetId, uploadedFile) {
  if (!uploadedFile) {
    throw new Error('Please select or drop a raw .csv dataset file before training.');
  }

  const formData = new FormData();
  formData.append('file', uploadedFile);

  const response = await fetch(`${API_BASE_URL}/api/v1/train/${datasetId}`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    let message = `Training error (${response.status})`;
    try {
      const errData = await response.json();
      if (errData?.detail) message = errData.detail;
    } catch {
      // Ignore JSON parse errors
    }
    throw new Error(message);
  }

  return response.json();
}

/**
 * Fetch saved version history (v1, v2, ...) for a dataset/model.
 */
export async function fetchDatasetVersions(datasetId) {
  const response = await fetch(`${API_BASE_URL}/api/v1/versions/${datasetId}`);
  if (!response.ok) {
    throw new Error(`Failed to fetch versions (${response.status})`);
  }
  return response.json();
}

/**
 * Fetch all saved SQLite training and prediction runs for a dataset/model.
 */
export async function fetchDatasetHistory(datasetId) {
  const response = await fetch(`${API_BASE_URL}/api/v1/history/${datasetId}`);
  if (!response.ok) {
    throw new Error(`Failed to fetch run history (${response.status})`);
  }
  return response.json();
}

/**
 * Build the download URL for a CSV file saved in SQLite.
 */
export function getUploadedFileDownloadUrl(fileId) {
  return `${API_BASE_URL}/api/v1/files/${fileId}/download`;
}

/**
 * Fetch paginated individual test rows stored in SQLite (test_records) for a run.
 */
export async function fetchRunTestRecords(runId, page = 1, pageSize = 10) {
  const response = await fetch(
    `${API_BASE_URL}/api/v1/runs/${runId}/records?page=${page}&page_size=${pageSize}`
  );
  if (!response.ok) {
    throw new Error(`Failed to fetch SQLite test records (${response.status})`);
  }
  return response.json();
}

/**
 * Build the download URL for all individual test rows stored in SQLite for a run.
 */
export function getRunTestCsvDownloadUrl(runId) {
  return `${API_BASE_URL}/api/v1/runs/${runId}/test-csv`;
}

/**
 * Remove all datasets from data/raw, data/train, data/test and clear version history.
 */
export async function resetDashboardAndDatasets() {
  const response = await fetch(`${API_BASE_URL}/api/v1/reset`, {
    method: 'POST',
  });
  if (!response.ok) {
    throw new Error(`Reset failed (${response.status})`);
  }
  return response.json();
}

/**
 * Upload a test CSV to the matching FastAPI inference endpoint and return evaluation results.
 */
export async function runModelEvaluation(datasetId, uploadedFile) {
  if (!uploadedFile) {
    throw new Error('Please upload a .csv test dataset file before running evaluation.');
  }

  const config = DATASET_CONFIGS.find((d) => d.id === datasetId) || DATASET_CONFIGS[0];
  const formData = new FormData();
  formData.append('file', uploadedFile);

  const response = await fetch(`${API_BASE_URL}${config.endpoint}`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    let message = `Backend error (${response.status})`;
    try {
      const errData = await response.json();
      if (errData?.detail) message = errData.detail;
    } catch {
      // Ignore JSON parse errors on non-JSON responses
    }
    throw new Error(message);
  }

  return response.json();
}

/**
 * Fallback preview payload used only before a real test CSV is uploaded.
 */
export function getPreviewPayload(datasetId) {
  const base = DUMMY_RESPONSES[datasetId] || DUMMY_RESPONSES.credit_card_fraud_detection;
  const config = DATASET_CONFIGS.find((d) => d.id === datasetId) || DATASET_CONFIGS[0];

  return {
    ...base,
    evaluated_file: `${config.expectedTestFile} (Preview)`,
    is_simulated: true,
  };
}
