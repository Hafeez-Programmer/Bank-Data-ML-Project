/**
 * Mock ML Inference Client (Dummy Data Only — No Backend API Integration)
 * Mirrors the FastAPI JSON response contracts from Stage 4 of the IDS Blueprint.
 */

export const DATASET_CONFIGS = [
  {
    id: 'credit_card_fraud_detection',
    label: 'Credit Card Fraud Detection',
    shortLabel: 'Fraud Detection',
    modelKey: 'fraud-knn',
    modelName: 'K-Nearest Neighbors (KNN)',
    paradigm: 'Supervised Classification (Imbalanced Binary)',
    expectedTestFile: 'credit_card_fraud_test.csv',
    description:
      'Detects fraudulent (1) vs. legitimate (0) transactions using StandardScaler + KNN (n_neighbors=5, weights=distance).',
    pipelineSteps: [
      { stage: 'Dataset', detail: 'credit_card_fraud_train.csv (80%) / test.csv (20%)' },
      { stage: 'Cleaning', detail: 'Stratified split preserving 0.17% fraud class ratio' },
      { stage: 'Transformation', detail: 'StandardScaler on Amount & PCA components V1–V28' },
    ],
  },
  {
    id: 'loan_data_unsupervised',
    label: 'Loan Data Unsupervised',
    shortLabel: 'Loan Clustering',
    modelKey: 'loan-clustering',
    modelName: 'K-Means Clustering',
    paradigm: 'Unsupervised Segmentation',
    expectedTestFile: 'loan_unsupervised_test.csv',
    description:
      'Segments borrowers into distinct risk & ownership clusters and flags accounts with two-year pending mortgage installments.',
    pipelineSteps: [
      { stage: 'Dataset', detail: 'loan_unsupervised_train.csv (80%) / test.csv (20%)' },
      { stage: 'Cleaning', detail: 'Missing numeric imputation & installment history filter' },
      { stage: 'Transformation', detail: 'OneHotEncoder (RENT, MORTGAGE, OWN) + StandardScaler' },
    ],
  },
  {
    id: 'loan_data_supervised',
    label: 'Loan Data Supervised',
    shortLabel: 'Loan Approval',
    modelKey: 'loan-supervised',
    modelName: 'Decision Tree Classifier',
    paradigm: 'Supervised Binary Classification',
    expectedTestFile: 'loan_supervised_test.csv',
    description:
      'Predicts Approved (1) vs. Non-Approved (0) loan applications conditioned on employment length, income, and credit history.',
    pipelineSteps: [
      { stage: 'Dataset', detail: 'loan_supervised_train.csv (80%) / test.csv (20%)' },
      { stage: 'Cleaning', detail: 'Impute employment length & income; stratified split' },
      { stage: 'Transformation', detail: 'Categorical encoding + DecisionTreeClassifier fit' },
    ],
  },
];

export const DUMMY_RESPONSES = {
  credit_card_fraud_detection: {
    dataset_name: 'credit_card_fraud_detection',
    model_used: 'K-Nearest Neighbors (KNN)',
    task_type: 'classification',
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
    model_used: 'K-Means Clustering',
    task_type: 'clustering',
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
 * Simulates running model evaluation locally using dummy data.
 * No network or API calls are made.
 */
export async function runDummyEvaluation(datasetId, uploadedFile = null) {
  await new Promise((resolve) => setTimeout(resolve, 450));

  const base = DUMMY_RESPONSES[datasetId] || DUMMY_RESPONSES.credit_card_fraud_detection;
  const config = DATASET_CONFIGS.find((d) => d.id === datasetId) || DATASET_CONFIGS[0];

  return {
    ...base,
    evaluated_file: uploadedFile ? uploadedFile.name : config.expectedTestFile,
    is_simulated: true,
  };
}
