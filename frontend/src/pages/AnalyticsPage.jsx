import { useEffect, useState } from 'react'
import { AlertCircle, ChevronDown, ChevronUp, Compass, Layers, Loader2 } from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { fetchAnalytics, fetchVisualizations, getVisualizationUrl } from '../services/api'

const TOOLTIP_STYLE = {
  background: '#080F16',
  border: '1px solid rgba(84,214,232,0.32)',
  borderRadius: '8px',
  color: '#F4F7F5',
  fontSize: '12px',
}

export function AnalyticsPage() {
  const [analytics, setAnalytics] = useState(null)
  const [visualizations, setVisualizations] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [importanceTab, setImportanceTab] = useState('selected')
  const [sectionFilter, setSectionFilter] = useState('all')
  const [galleryOpen, setGalleryOpen] = useState(false)

  useEffect(() => {
    let active = true
    Promise.all([fetchAnalytics(), fetchVisualizations()])
      .then(([analyticsData, vizData]) => {
        if (!active) return
        setAnalytics(analyticsData)
        setVisualizations(vizData?.visualizations || [])
      })
      .catch((err) => {
        if (active) setError(err.message || 'Unable to load backend analytics.')
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [])

  if (loading) {
    return (
      <div className="container" style={{ padding: '80px 24px', textAlign: 'center' }}>
        <Loader2 size={32} color="#16C784" className="orbit-spin-slow" />
        <p style={{ color: 'var(--text-muted)', marginTop: '12px' }}>
          Loading actual ML experiment results from FastAPI...
        </p>
      </div>
    )
  }

  if (error || !analytics) {
    return (
      <div className="container" style={{ padding: '64px 24px' }}>
        <div className="alert-banner error">
          <AlertCircle size={20} style={{ flexShrink: 0 }} />
          <div>
            <strong>Failed to load analytics data.</strong>
            <div>{error || 'No evaluation results returned by backend.'}</div>
          </div>
        </div>
      </div>
    )
  }

  const stats = analytics.dataset_statistics
  const evaluation = analytics.evaluation
  const selectedMetrics = evaluation.selected_model_metrics
  const modelComparison = evaluation.model_comparison || []
  const cv = evaluation.cross_validation
  const tuning = evaluation.tuning_info

  const activeImportance =
    importanceTab === 'tree' && evaluation.secondary_tree_importance
      ? evaluation.secondary_tree_importance
      : evaluation.feature_importance

  const importanceData = (activeImportance?.top_features || []).map((item) => ({
    name: item.feature,
    value:
      activeImportance.method === 'linear_coefficients'
        ? item.standardized_effect
        : item.importance,
  }))

  const scatterData = evaluation.actual_vs_predicted_points || []
  const residualPoints = scatterData.map((pt) => ({
    predicted: pt.predicted,
    residual: pt.residual,
  }))

  const minDiag = Math.min(...scatterData.map((d) => Math.min(d.actual, d.predicted)), 300)
  const maxDiag = Math.max(...scatterData.map((d) => Math.max(d.actual, d.predicted)), 8000)

  const classification = analytics.classification || null
  const clsComparison = classification?.classifier_comparison || []
  const clsCm = classification?.confusion_matrix
  const clsShortNames = ['Low', 'Moderate', 'High']

  const clustering = analytics.clustering || null
  const clusterProfiles = clustering?.cluster_profiles || []
  const kEvaluation = clustering?.k_evaluation || []
  const pcaScatter = clustering?.pca?.scatter_points || []
  const pcaVariance = clustering?.pca?.explained_variance_ratio || { pc1: 0, pc2: 0, total: 0 }
  const pcaClusters = clusterProfiles.map((prof) => ({
    ...prof,
    points: pcaScatter.filter((pt) => pt.cluster_id === prof.cluster_id),
  }))

  const clsReportEntries = ['Low Emission', 'Moderate Emission', 'High Emission', 'macro avg', 'weighted avg'].filter(
    (k) => classification?.classification_report?.[k]
  )
  const showRegressionSection = sectionFilter === 'all' || sectionFilter === 'regression'
  const showClassificationSection = (sectionFilter === 'all' || sectionFilter === 'classification') && classification
  const showClusteringSection = (sectionFilter === 'all' || sectionFilter === 'clustering') && clustering

  return (
    <div className="container" style={{ paddingBottom: '72px' }}>
      <section className="page-hero">
        <div className="eyebrow">
          <span className="eyebrow-bar" />
          Experimental Results &amp; Diagnostics
        </div>
        <h1>ML Analytics Dashboard</h1>
        <p>
          Every chart and metric below is loaded directly from backend-generated training reports on the 10,000-row Carbon Emission dataset (80/20 train-test split, random_state=42).
        </p>

        <div className="domain-tabs" role="tablist" aria-label="Analytics sections" style={{ marginTop: '20px', marginBottom: 0 }}>
          {[
            { id: 'all', label: 'All Analytics' },
            { id: 'regression', label: 'A. Regression' },
            { id: 'classification', label: 'B. Classification' },
            { id: 'clustering', label: 'C. Clustering' },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={sectionFilter === tab.id}
              className={`domain-tab ${sectionFilter === tab.id ? 'active' : ''}`}
              onClick={() => setSectionFilter(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </section>

      {showRegressionSection && (
      <>

      {/* TOP KPI STRIP */}
      <section className="kpi-strip" aria-label="Key experimental metrics">
        <div className="kpi-cell">
          <small>Dataset Size</small>
          <strong className="tabular">
            {stats.dataset_shape.rows.toLocaleString()} × {stats.dataset_shape.columns}
          </strong>
        </div>
        <div className="kpi-cell">
          <small>Input Features</small>
          <strong className="tabular">{stats.input_feature_count}</strong>
        </div>
        <div className="kpi-cell">
          <small>Models Evaluated</small>
          <strong className="tabular">{modelComparison.length}</strong>
        </div>
        <div className="kpi-cell highlight">
          <small>Selected Model</small>
          <strong style={{ color: 'var(--emerald)', fontSize: '1.06rem' }}>
            {evaluation.selected_model}
          </strong>
        </div>
        <div className="kpi-cell">
          <small>Test R² Score</small>
          <strong className="tabular" style={{ color: 'var(--cyan)' }}>
            {selectedMetrics.R2.toFixed(4)}
          </strong>
        </div>
        <div className="kpi-cell">
          <small>Test MAE</small>
          <strong className="tabular">{selectedMetrics.MAE.toFixed(2)}</strong>
        </div>
        <div className="kpi-cell">
          <small>Test RMSE</small>
          <strong className="tabular">{selectedMetrics.RMSE.toFixed(2)}</strong>
        </div>
      </section>

      {/* 1. CARBON EMISSION DISTRIBUTION + 2. MODEL COMPARISON TABLE */}
      <div className="two-col-grid" style={{ marginBottom: '24px' }}>
        <div className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h2>1. Carbon Emission Distribution</h2>
              <p>
                Mean: {stats.target_stats.mean} · Median: {stats.target_stats.median} · Std: {stats.target_stats.std} · Skewness: {stats.target_stats.skewness}
              </p>
            </div>
          </div>
          <div style={{ width: '100%', height: '300px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={stats.target_histogram} margin={{ top: 10, right: 16, left: 0, bottom: 16 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                <XAxis dataKey="midpoint" stroke="#9BAAA5" fontSize={11} />
                <YAxis stroke="#9BAAA5" fontSize={11} />
                <Tooltip
                  contentStyle={TOOLTIP_STYLE}
                  labelFormatter={(val, payload) => `Range: ${payload?.[0]?.payload?.range || val}`}
                  formatter={(v) => [v, 'Records']}
                />
                <Bar dataKey="count" fill="#16C784" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h2>2. Model Comparison (Hold-Out Test Set)</h2>
              <p>2,000 unseen test records · 5-Fold CV Mean R² ({evaluation.selected_model}): {cv.mean_r2} ± {cv.std_r2}</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th>R²</th>
                  <th>RMSE</th>
                  <th>MAE</th>
                  <th>MSE</th>
                  <th>Train (s)</th>
                </tr>
              </thead>
              <tbody>
                {modelComparison.map((row) => {
                  const isBest = row.Model === evaluation.selected_model
                  return (
                    <tr key={row.Model} className={isBest ? 'best-row' : ''}>
                      <td style={{ fontWeight: 600 }}>
                        {row.Model}{' '}
                        {isBest && <span className="badge badge-emerald" style={{ marginLeft: '6px' }}>Selected</span>}
                      </td>
                      <td className="tabular" style={{ color: isBest ? 'var(--emerald)' : 'inherit', fontWeight: 600 }}>
                        {Number(row.R2).toFixed(4)}
                      </td>
                      <td className="tabular">{Number(row.RMSE).toFixed(2)}</td>
                      <td className="tabular">{Number(row.MAE).toFixed(2)}</td>
                      <td className="tabular">{Number(row.MSE).toLocaleString('en-US', { maximumFractionDigits: 1 })}</td>
                      <td className="tabular">{Number(row.Train_Time_sec).toFixed(2)}s</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* 3, 4, 5: R2, RMSE, MAE COMPARISON CHARTS */}
      <div className="two-col-grid" style={{ marginBottom: '24px' }}>
        <div className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h3>3. R² Score Comparison</h3>
              <p>Higher R² indicates more variance in CarbonEmission explained (max 1.0)</p>
            </div>
          </div>
          <div style={{ width: '100%', height: '295px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelComparison} margin={{ top: 10, right: 16, left: 0, bottom: 38 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                <XAxis dataKey="Model" stroke="#9BAAA5" fontSize={10.5} interval={0} angle={-24} textAnchor="end" height={72} />
                <YAxis domain={[0.65, 1.0]} stroke="#9BAAA5" fontSize={11} />
                <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => [Number(v).toFixed(4), 'R² Score']} />
                <Bar dataKey="R2" fill="#16C784" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h3>4. RMSE Comparison</h3>
              <p>Root Mean Squared Error in CarbonEmission units (lower is better)</p>
            </div>
          </div>
          <div style={{ width: '100%', height: '295px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelComparison} margin={{ top: 10, right: 16, left: 0, bottom: 38 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                <XAxis dataKey="Model" stroke="#9BAAA5" fontSize={10.5} interval={0} angle={-24} textAnchor="end" height={72} />
                <YAxis stroke="#9BAAA5" fontSize={11} />
                <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => [Number(v).toFixed(2), 'RMSE']} />
                <Bar dataKey="RMSE" fill="#54D6E8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="two-col-grid" style={{ marginBottom: '24px' }}>
        <div className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h3>5. MAE Comparison</h3>
              <p>Mean Absolute Error across 2,000 test records (lower is better)</p>
            </div>
          </div>
          <div style={{ width: '100%', height: '295px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelComparison} margin={{ top: 10, right: 16, left: 0, bottom: 38 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                <XAxis dataKey="Model" stroke="#9BAAA5" fontSize={10.5} interval={0} angle={-24} textAnchor="end" height={72} />
                <YAxis stroke="#9BAAA5" fontSize={11} />
                <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => [Number(v).toFixed(2), 'MAE']} />
                <Bar dataKey="MAE" fill="#B8F36B" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* 6. FEATURE IMPORTANCE */}
        <div className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h3>6. Feature Importance ({activeImportance?.model_name})</h3>
              <p>{activeImportance?.note}</p>
            </div>
            {evaluation.secondary_tree_importance && (
              <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className={`btn btn-sm ${importanceTab === 'selected' ? 'btn-primary' : 'btn-ghost'}`}
                  onClick={() => setImportanceTab('selected')}
                >
                  {evaluation.feature_importance?.model_name}
                </button>
                <button
                  type="button"
                  className={`btn btn-sm ${importanceTab === 'tree' ? 'btn-primary' : 'btn-ghost'}`}
                  onClick={() => setImportanceTab('tree')}
                >
                  {evaluation.secondary_tree_importance?.model_name}
                </button>
              </div>
            )}
          </div>
          <div style={{ width: '100%', height: '310px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={importanceData} layout="vertical" margin={{ top: 4, right: 20, left: 10, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                <XAxis type="number" stroke="#9BAAA5" fontSize={11} />
                <YAxis type="category" dataKey="name" width={198} stroke="#E2ECE9" fontSize={10.5} />
                <ReferenceLine x={0} stroke="#9BAAA5" />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="value" isAnimationActive={false} radius={[0, 4, 4, 0]}>
                  {importanceData.map((entry, idx) => (
                    <Cell key={idx} fill={entry.value >= 0 ? '#16C784' : '#54D6E8'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* 7. ACTUAL VS PREDICTED + 8. RESIDUAL ANALYSIS */}
      <div className="two-col-grid" style={{ marginBottom: '24px' }}>
        <div className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h3>7. Actual vs Predicted ({evaluation.selected_model})</h3>
              <p>350 sampled hold-out test points; diagonal alignment indicates strong linear fit</p>
            </div>
          </div>
          <div style={{ width: '100%', height: '300px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 16, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                <XAxis type="number" dataKey="actual" name="Actual" stroke="#9BAAA5" fontSize={11} domain={[minDiag, maxDiag]} />
                <YAxis type="number" dataKey="predicted" name="Predicted" stroke="#9BAAA5" fontSize={11} domain={[minDiag, maxDiag]} />
                <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ strokeDasharray: '3 3' }} />
                <ReferenceLine
                  segment={[
                    { x: minDiag, y: minDiag },
                    { x: maxDiag, y: maxDiag },
                  ]}
                  stroke="#B8F36B"
                  strokeDasharray="5 4"
                />
                <Scatter name="Test Records" data={scatterData} fill="#54D6E8" fillOpacity={0.62} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h3>8. Residual Analysis (Actual − Predicted)</h3>
              <p>
                Mean residual: {evaluation.residual_summary.mean} · Std: {evaluation.residual_summary.std}
              </p>
            </div>
          </div>
          <div style={{ width: '100%', height: '300px' }}>
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 10, right: 16, bottom: 16, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                <XAxis type="number" dataKey="predicted" name="Predicted" stroke="#9BAAA5" fontSize={11} />
                <YAxis type="number" dataKey="residual" name="Residual" stroke="#9BAAA5" fontSize={11} />
                <ReferenceLine y={0} stroke="#B8F36B" strokeDasharray="5 4" />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Scatter name="Residuals" data={residualPoints} fill="#16C784" fillOpacity={0.62} />
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* CROSS VALIDATION + TUNING + UNSEEN SAMPLES */}
      <div className="two-col-grid" style={{ marginBottom: '24px' }}>
        <div className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h3>5-Fold Cross-Validation &amp; Hyperparameter Tuning</h3>
              <p>Training-set validation only (test set kept completely independent)</p>
            </div>
          </div>
          <div className="spec-list" style={{ marginTop: 0 }}>
            <div className="spec-row">
              <div>
                <strong>5-Fold CV ({cv.model})</strong>
                <span>{cv.remarks}</span>
              </div>
            </div>
            <div className="spec-row" style={{ borderLeftColor: 'var(--cyan)' }}>
              <div>
                <strong>Random Forest GridSearchCV ({tuning.total_fits} fits)</strong>
                <span>
                  Best params:{' '}
                  {Object.entries(tuning.best_params || {})
                    .map(([k, v]) => `${k}=${v === null ? 'None' : v}`)
                    .join(', ')}{' '}
                  · Best CV R² = {tuning.best_cv_r2} · Final Test R² = {tuning.test_metrics.R2} (RMSE{' '}
                  {tuning.test_metrics.RMSE})
                </span>
              </div>
            </div>
          </div>
        </div>

        <div className="panel-box" style={{ marginBottom: 0 }}>
          <div className="panel-header">
            <div>
              <h3>Unseen Test Record Predictions</h3>
              <p>Inference verified on held-out records never seen during training</p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Transport / Air</th>
                  <th>Km</th>
                  <th>Actual</th>
                  <th>Predicted</th>
                  <th>Abs Error</th>
                </tr>
              </thead>
              <tbody>
                {(evaluation.unseen_samples || []).map((s) => (
                  <tr key={s.sample_index}>
                    <td className="tabular">{s.sample_index}</td>
                    <td>
                      {s.transport} · {s.air_travel}
                    </td>
                    <td className="tabular">{s.vehicle_distance_km}</td>
                    <td className="tabular">{s.actual}</td>
                    <td className="tabular" style={{ color: 'var(--emerald)', fontWeight: 600 }}>
                      {s.predicted}
                    </td>
                    <td className="tabular">{s.absolute_error}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* SECTION B: EMISSION CLASSIFICATION PERFORMANCE */}
      </>
      )}
      {showClassificationSection && (
        <section aria-label="Emission Classification Performance">
          <div className="analytics-section-divider">
            <div className="eyebrow">
              <Layers size={14} color="#54D6E8" />
              Independent Supervised Classification
            </div>
            <h2>Emission Classification Performance</h2>
            <p>
              Five classifiers trained independently on the 19 lifestyle inputs using training-split 33rd and 67th percentile boundaries (Low ≤{' '}
              {classification.thresholds.low_max.toLocaleString('en-US')} units, Moderate ≤{' '}
              {classification.thresholds.moderate_max.toLocaleString('en-US')} units).
            </p>
          </div>

          <section className="kpi-strip" style={{ gridTemplateColumns: 'repeat(4, 1fr)' }} aria-label="Classification KPIs">
            <div className="kpi-cell highlight">
              <small>Best Classifier (Macro F1)</small>
              <strong style={{ color: 'var(--emerald)', fontSize: '1.06rem' }}>
                {classification.selected_classifier}
              </strong>
            </div>
            <div className="kpi-cell">
              <small>Test Accuracy</small>
              <strong className="tabular" style={{ color: 'var(--cyan)' }}>
                {(classification.selected_metrics.Accuracy * 100).toFixed(2)}%
              </strong>
            </div>
            <div className="kpi-cell">
              <small>Macro F1-Score</small>
              <strong className="tabular">{classification.selected_metrics.Macro_F1.toFixed(4)}</strong>
            </div>
            <div className="kpi-cell">
              <small>Weighted F1-Score</small>
              <strong className="tabular">{classification.selected_metrics.Weighted_F1.toFixed(4)}</strong>
            </div>
          </section>

          <div className="two-col-grid" style={{ marginBottom: '24px' }}>
            <div className="panel-box" style={{ marginBottom: 0 }}>
              <div className="panel-header">
                <div>
                  <h3>Classifier Benchmark (2,000 Test Records)</h3>
                  <p>{classification.cross_validation?.remarks}</p>
                </div>
              </div>
              <div className="table-wrap" style={{ marginBottom: '18px' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Classifier</th>
                      <th>Accuracy</th>
                      <th>Macro F1</th>
                      <th>Weighted F1</th>
                      <th>Train (s)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {clsComparison.map((row) => {
                      const isBest = row.Model === classification.selected_classifier
                      return (
                        <tr key={row.Model} className={isBest ? 'best-row' : ''}>
                          <td style={{ fontWeight: 600 }}>
                            {row.Model}{' '}
                            {isBest && <span className="badge badge-emerald" style={{ marginLeft: '6px' }}>Selected</span>}
                          </td>
                          <td className="tabular">{(Number(row.Accuracy) * 100).toFixed(2)}%</td>
                          <td className="tabular" style={{ color: isBest ? 'var(--emerald)' : 'inherit', fontWeight: 600 }}>
                            {Number(row.Macro_F1).toFixed(4)}
                          </td>
                          <td className="tabular">{Number(row.Weighted_F1).toFixed(4)}</td>
                          <td className="tabular">{Number(row.Train_Time_sec).toFixed(2)}s</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>

              <div style={{ width: '100%', height: '245px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={clsComparison} margin={{ top: 8, right: 16, left: 0, bottom: 32 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                    <XAxis dataKey="Model" stroke="#9BAAA5" fontSize={10.5} interval={0} angle={-18} textAnchor="end" height={60} />
                    <YAxis domain={[0.5, 1.0]} stroke="#9BAAA5" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Bar dataKey="Macro_F1" name="Macro F1" fill="#16C784" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="Accuracy" name="Accuracy" fill="#54D6E8" radius={[4, 4, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-box" style={{ marginBottom: 0 }}>
              <div className="panel-header">
                <div>
                  <h3>Confusion Matrix &amp; Class Distribution</h3>
                  <p>Actual vs predicted categories for {classification.selected_classifier} on the hold-out test split</p>
                </div>
              </div>

              {clsCm && (
                <div style={{ marginBottom: '20px' }}>
                  <div className="cm-matrix-wrap" role="table" aria-label="Classification confusion matrix">
                    <div className="cm-axis-label" style={{ textAlign: 'left' }}>Actual \ Pred</div>
                    {clsShortNames.map((lbl) => (
                      <div key={lbl} className="cm-axis-label">
                        {lbl}
                      </div>
                    ))}
                    {clsCm.matrix.map((rowVals, rIdx) => (
                      <div key={rIdx} style={{ display: 'contents' }}>
                        <div className="cm-axis-label" style={{ textAlign: 'left', color: 'var(--text-primary)' }}>
                          {clsShortNames[rIdx]}
                        </div>
                        {rowVals.map((count, cIdx) => {
                          const isDiag = rIdx === cIdx
                          return (
                            <div
                              key={`${rIdx}-${cIdx}`}
                              className="cm-cell"
                              style={{
                                borderColor: isDiag ? 'var(--border-emerald)' : 'var(--border-subtle)',
                                background: isDiag ? 'rgba(22, 199, 132, 0.14)' : 'var(--bg-primary)',
                              }}
                            >
                              <strong className="tabular" style={{ color: isDiag ? 'var(--emerald)' : 'var(--text-primary)' }}>
                                {count}
                              </strong>
                              <span>{isDiag ? 'Correct' : 'Misclassified'}</span>
                            </div>
                          )
                        })}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div style={{ width: '100%', height: '215px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={classification.test_distribution || []} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                    <XAxis dataKey="category" stroke="#9BAAA5" fontSize={11} />
                    <YAxis stroke="#9BAAA5" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v, _n, p) => [`${v} records (${p?.payload?.percentage}%)`, 'Test Split']} />
                    <Bar dataKey="count" isAnimationActive={false} radius={[4, 4, 0, 0]}>
                      {(classification.test_distribution || []).map((entry, idx) => (
                        <Cell
                          key={idx}
                          fill={entry.category === 'Low Emission' ? '#16C784' : entry.category === 'Moderate Emission' ? '#F5B841' : '#F87171'}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p style={{ fontSize: '0.78rem', color: 'var(--text-dim)', margin: '10px 0 0', lineHeight: 1.55 }}>
                {classification.limitation_note}
              </p>
            </div>
          </div>

          {clsReportEntries.length > 0 && (
            <div className="panel-box" style={{ marginBottom: '24px' }}>
              <div className="panel-header">
                <div>
                  <h3>Classification Report ({classification.selected_classifier})</h3>
                  <p>Per-class precision, recall, F1-score, and test support across all 2,000 held-out records</p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Class / Average</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1-Score</th>
                      <th>Support</th>
                    </tr>
                  </thead>
                  <tbody>
                    {clsReportEntries.map((lbl) => {
                      const entry = classification.classification_report[lbl]
                      return (
                        <tr key={lbl}>
                          <td style={{ fontWeight: 600 }}>{lbl}</td>
                          <td className="tabular">{Number(entry.precision).toFixed(4)}</td>
                          <td className="tabular">{Number(entry.recall).toFixed(4)}</td>
                          <td className="tabular" style={{ color: 'var(--emerald)', fontWeight: 600 }}>
                            {Number(entry.f1_score).toFixed(4)}
                          </td>
                          <td className="tabular">{entry.support}</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>
      )}

      {/* SECTION C: LIFESTYLE SEGMENTATION (K-MEANS CLUSTERING) */}
      {showClusteringSection && (
        <section aria-label="Lifestyle Segmentation">
          <div className="analytics-section-divider">
            <div className="eyebrow">
              <Compass size={14} color="#16C784" />
              Unsupervised K-Means Clustering (No CarbonEmission Input)
            </div>
            <h2>Lifestyle Segmentation</h2>
            <p>{clustering.selection_rationale}</p>
          </div>

          <section className="kpi-strip" style={{ gridTemplateColumns: 'repeat(4, 1fr)' }} aria-label="Clustering KPIs">
            <div className="kpi-cell highlight">
              <small>Discovered Lifestyle Groups</small>
              <strong className="tabular" style={{ color: 'var(--emerald)' }}>
                K = {clustering.selected_k}
              </strong>
            </div>
            <div className="kpi-cell">
              <small>Train Silhouette Score</small>
              <strong className="tabular" style={{ color: 'var(--cyan)' }}>
                {clustering.silhouette_score.toFixed(4)}
              </strong>
            </div>
            <div className="kpi-cell">
              <small>Held-Out Test Silhouette</small>
              <strong className="tabular">{clustering.test_silhouette_score.toFixed(4)}</strong>
            </div>
            <div className="kpi-cell">
              <small>PCA 2D Variance Explained</small>
              <strong className="tabular">{(pcaVariance.total * 100).toFixed(2)}%</strong>
            </div>
          </section>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))',
              gap: '18px',
              marginBottom: '24px',
            }}
          >
            {clusterProfiles.map((prof) => (
              <div key={prof.cluster_id} className="panel-box" style={{ marginBottom: 0 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px', gap: '8px' }}>
                  <span className="badge" style={{ background: `${prof.color}22`, color: prof.color, border: `1px solid ${prof.color}55` }}>
                    {prof.population_percentage}% of population
                  </span>
                  <span className="tabular" style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                    {prof.record_count.toLocaleString('en-US')} records
                  </span>
                </div>
                <h3 style={{ marginBottom: '8px', color: prof.color }}>{prof.cluster_name}</h3>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem', lineHeight: 1.6, marginBottom: '14px' }}>
                  {prof.description}
                </p>
                <div className="results-meta-grid" style={{ gridTemplateColumns: 'repeat(2, 1fr)', marginTop: 0, marginBottom: '12px' }}>
                  <div className="meta-tile">
                    <small>Mean Emission</small>
                    <strong className="tabular">{prof.mean_emission.toLocaleString('en-US')} units</strong>
                  </div>
                  <div className="meta-tile">
                    <small>Median (Min–Max)</small>
                    <strong className="tabular" style={{ fontSize: '0.88rem' }}>
                      {prof.median_emission.toLocaleString('en-US')} ({prof.min_emission}–{prof.max_emission})
                    </strong>
                  </div>
                </div>
                <div style={{ fontSize: '0.78rem', color: 'var(--text-dim)', lineHeight: 1.55 }}>
                  {(prof.distinguishing_characteristics || []).slice(0, 2).map((ch, idx) => (
                    <div key={idx}>• {ch}</div>
                  ))}
                </div>
              </div>
            ))}
          </div>

          <div className="two-col-grid" style={{ marginBottom: '24px' }}>
            <div className="panel-box" style={{ marginBottom: 0 }}>
              <div className="panel-header">
                <div>
                  <h3>Average Emission &amp; Population by Group</h3>
                  <p>Post-hoc observed CarbonEmission mean across lifestyle clusters (correlation, not causation)</p>
                </div>
              </div>
              <div style={{ width: '100%', height: '300px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={clusterProfiles} margin={{ top: 10, right: 16, left: 0, bottom: 26 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                    <XAxis dataKey="cluster_name" stroke="#9BAAA5" fontSize={10.5} interval={0} angle={-12} textAnchor="end" height={54} />
                    <YAxis stroke="#9BAAA5" fontSize={11} />
                    <Tooltip
                      contentStyle={TOOLTIP_STYLE}
                      formatter={(val, _n, props) => [
                        `${Number(val).toLocaleString('en-US')} units (${props?.payload?.population_percentage}% share)`,
                        'Mean Emission',
                      ]}
                    />
                    <Bar dataKey="mean_emission" isAnimationActive={false} radius={[4, 4, 0, 0]}>
                      {clusterProfiles.map((entry) => (
                        <Cell key={entry.cluster_id} fill={entry.color} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-box" style={{ marginBottom: 0 }}>
              <div className="panel-header">
                <div>
                  <h3>PCA 2D Lifestyle Projection</h3>
                  <p>
                    PC1 ({(pcaVariance.pc1 * 100).toFixed(1)}%) vs PC2 ({(pcaVariance.pc2 * 100).toFixed(1)}%) · Total explained:{' '}
                    {(pcaVariance.total * 100).toFixed(2)}%
                  </p>
                </div>
              </div>
              <div style={{ width: '100%', height: '300px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 16, bottom: 10, left: 0 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                    <XAxis type="number" dataKey="pc1" name="PC1" stroke="#9BAAA5" fontSize={11} />
                    <YAxis type="number" dataKey="pc2" name="PC2" stroke="#9BAAA5" fontSize={11} />
                    <Tooltip
                      contentStyle={TOOLTIP_STYLE}
                      formatter={(v, name) => [v, name]}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    {pcaClusters.map((grp) => (
                      <Scatter
                        key={grp.cluster_id}
                        name={grp.cluster_name}
                        data={grp.points}
                        fill={grp.color}
                        fillOpacity={0.7}
                      />
                    ))}
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="two-col-grid" style={{ marginBottom: '24px' }}>
            <div className="panel-box" style={{ marginBottom: 0 }}>
              <div className="panel-header">
                <div>
                  <h3>Elbow Method (Inertia vs K=2..8)</h3>
                  <p>Within-cluster sum of squares on training features</p>
                </div>
              </div>
              <div style={{ width: '100%', height: '250px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={kEvaluation} margin={{ top: 10, right: 16, left: 6, bottom: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                    <XAxis dataKey="k" stroke="#9BAAA5" fontSize={11} />
                    <YAxis stroke="#9BAAA5" fontSize={11} domain={['auto', 'auto']} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => [Number(v).toLocaleString('en-US'), 'Inertia']} />
                    <Line type="monotone" dataKey="inertia" stroke="#54D6E8" strokeWidth={2.5} dot={{ r: 4, fill: '#B8F36B' }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="panel-box" style={{ marginBottom: 0 }}>
              <div className="panel-header">
                <div>
                  <h3>Silhouette Score Comparison (K=2..8)</h3>
                  <p>Cluster separation quality across candidate cluster counts</p>
                </div>
              </div>
              <div style={{ width: '100%', height: '250px' }}>
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={kEvaluation} margin={{ top: 10, right: 16, left: 0, bottom: 10 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                    <XAxis dataKey="k" stroke="#9BAAA5" fontSize={11} />
                    <YAxis stroke="#9BAAA5" fontSize={11} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => [Number(v).toFixed(4), 'Silhouette Score']} />
                    <Bar dataKey="silhouette_score" isAnimationActive={false} radius={[4, 4, 0, 0]}>
                      {kEvaluation.map((entry) => (
                        <Cell key={entry.k} fill={entry.k === clustering.selected_k ? '#B8F36B' : '#16C784'} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
          <p style={{ fontSize: '0.8rem', color: 'var(--text-dim)', marginTop: '-10px', marginBottom: '24px' }}>
            {clustering.evaluation_note}
          </p>
        </section>
      )}

      {/* GENERATED ACADEMIC FIGURES GALLERY */}
      <div className="panel-box">
        <button
          type="button"
          className="accordion-trigger"
          style={{ padding: 0 }}
          onClick={() => setGalleryOpen((prev) => !prev)}
          aria-expanded={galleryOpen}
        >
          <span>Generated Academic EDA &amp; Evaluation Figures ({visualizations.length} saved plots)</span>
          {galleryOpen ? <ChevronUp size={20} /> : <ChevronDown size={20} />}
        </button>

        {galleryOpen && (
          <div className="figures-grid" style={{ marginTop: '20px' }}>
            {visualizations.map((fig) => (
              <figure key={fig.id} className="figure-item" style={{ margin: 0 }}>
                <img src={getVisualizationUrl(fig.url)} alt={fig.title} loading="lazy" />
                <figcaption className="figure-caption">{fig.title}</figcaption>
              </figure>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
