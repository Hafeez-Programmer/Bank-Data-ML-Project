import React from 'react';
import {
  Database,
  Sparkles,
  SlidersHorizontal,
  Target,
  BarChart3,
  Boxes,
  GitBranch,
  Network,
  ShieldCheck,
} from 'lucide-react';

const NAV_GROUPS = [
  {
    title: 'Data Pipeline',
    items: [
      { id: 'pipeline-dataset', label: 'Dataset', icon: Database, sectionId: 'pipeline-section' },
      { id: 'pipeline-cleaning', label: 'Cleaning', icon: Sparkles, sectionId: 'pipeline-section' },
      { id: 'pipeline-transform', label: 'Transformation', icon: SlidersHorizontal, sectionId: 'pipeline-section' },
    ],
  },
  {
    title: 'Evaluation',
    items: [
      { id: 'eval-accuracy', label: 'Accuracy', icon: Target, sectionId: 'metrics-section' },
      { id: 'eval-results', label: 'Results', icon: BarChart3, sectionId: 'predictions-section' },
    ],
  },
  {
    title: 'Models',
    items: [
      {
        id: 'model-clustering',
        label: 'Clustering',
        sublabel: 'K-Means',
        icon: Boxes,
        datasetId: 'loan_data_unsupervised',
      },
      {
        id: 'model-dt',
        label: 'Decision Tree',
        sublabel: 'Loan Approval',
        icon: GitBranch,
        datasetId: 'loan_data_supervised',
      },
      {
        id: 'model-knn',
        label: '1D-CNN',
        sublabel: 'Fraud Detection',
        icon: Network,
        datasetId: 'credit_card_fraud_detection',
      },
    ],
  },
];

export default function Sidebar({
  activeDatasetId,
  activeSection,
  backendOnline,
  onSelectDataset,
  onSelectSection,
}) {
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-icon">
          <ShieldCheck size={20} />
        </div>
        <div>
          <div className="brand-title">IDS ML Studio</div>
          <div className="brand-subtitle">Bank Data Pipeline</div>
        </div>
      </div>

      <nav className="sidebar-nav" aria-label="Dashboard navigation">
        {NAV_GROUPS.map((group) => (
          <div key={group.title} className="nav-group">
            <div className="nav-group-title">{group.title}</div>
            <ul className="nav-list">
              {group.items.map((item) => {
                const Icon = item.icon;
                const isModel = Boolean(item.datasetId);
                const isActive = isModel
                  ? activeDatasetId === item.datasetId
                  : activeSection === item.id;

                return (
                  <li key={item.id}>
                    <button
                      type="button"
                      className={`nav-item ${isActive ? 'active' : ''}`}
                      onClick={() => {
                        if (isModel) {
                          onSelectDataset(item.datasetId);
                        } else {
                          onSelectSection(item.id, item.sectionId);
                        }
                      }}
                    >
                      <Icon size={16} className="nav-item-icon" />
                      <span className="nav-item-text">{item.label}</span>
                      {item.sublabel && (
                        <span className="nav-item-badge">{item.sublabel}</span>
                      )}
                    </button>
                  </li>
                );
              })}
            </ul>
          </div>
        ))}
      </nav>

      <div className="sidebar-footer">
        <div className="demo-pill">
          <span className={`demo-dot ${backendOnline ? 'online' : ''}`} />
          <span>{backendOnline ? 'FastAPI Connected' : 'Backend Offline'}</span>
        </div>
        <p className="sidebar-note">
          {backendOnline
            ? 'Live inference connected to FastAPI on port 8000.'
            : 'Start uvicorn app.main:app to run live CSV inference.'}
        </p>
      </div>
    </aside>
  );
}
