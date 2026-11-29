import { useMemo, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import {
  AlertTriangle,
  ArrowLeft,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Compass,
  Info,
  Layers,
  Lightbulb,
  SlidersHorizontal,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { EmissionGauge } from '../components/EmissionGauge'

function formatOrdinal(num) {
  const rounded = Math.round(Number(num))
  const mod100 = rounded % 100
  if (mod100 >= 11 && mod100 <= 13) return `${rounded}th`
  switch (rounded % 10) {
    case 1:
      return `${rounded}st`
    case 2:
      return `${rounded}nd`
    case 3:
      return `${rounded}rd`
    default:
      return `${rounded}th`
  }
}

function getCategoryStyle(category) {
  const norm = String(category || '').toLowerCase()
  if (norm.includes('low')) {
    return { badgeClass: 'badge-emerald', barColor: '#16C784', textColor: 'var(--emerald)' }
  }
  if (norm.includes('moderate')) {
    return { badgeClass: 'badge-amber', barColor: '#F5B841', textColor: 'var(--amber)' }
  }
  return { badgeClass: 'badge-danger', barColor: '#F87171', textColor: 'var(--danger)' }
}

function getCategoryMeaning(category) {
  const norm = String(category || '').toLowerCase()
  if (norm.includes('low')) {
    return ''
  }
  if (norm.includes('moderate')) {
    return ''
  }
  return ''
}

export function ResultsPage() {
  const location = useLocation()
  const [summaryOpen, setSummaryOpen] = useState(true)
  const [activeTab, setActiveTab] = useState('all')

  const result = useMemo(() => {
    if (location.state?.result) return location.state.result
    try {
      const cached = sessionStorage.getItem('carbonwise_last_result')
      return cached ? JSON.parse(cached) : null
    } catch {
      return null
    }
  }, [location.state])

  if (!result) {
    return (
      <div className="container" style={{ padding: '72px 24px', textAlign: 'center' }}>
        <div className="panel-box" style={{ maxWidth: '580px', margin: '0 auto' }}>
          <SlidersHorizontal size={32} color="#54D6E8" style={{ marginBottom: '12px' }} />
          <h1 style={{ fontSize: '1.75rem', marginBottom: '10px' }}>No Prediction Generated Yet</h1>
          <p style={{ color: 'var(--text-muted)', marginBottom: '24px' }}>
            Complete the 5-step lifestyle questionnaire to generate a live Machine Learning estimate from the CarbonWise backend.
          </p>
          <Link to="/predict" className="btn btn-primary">
            Go to Carbon Footprint Predictor
          </Link>
        </div>
      </div>
    )
  }

  const {
    predicted_carbon_emission: predicted,
    selected_model: selectedModel,
    model_version: modelVersion,
    prediction_status: status,
    classification,
    clustering,
    submitted_summary: summary,
    dataset_reference: refStats,
    contribution_method: contribMethod,
    contribution_note: contribNote,
    feature_contributions: contributions = [],
    recommendations = [],
    disclaimer,
  } = result

  const clsStyle = classification ? getCategoryStyle(classification.category) : null

  const topContributions = contributions.slice(0, 10).map((c) => ({
    name: c.feature,
    contribution: c.contribution,
    submitted: c.submitted_value,
  }))

  const referenceBars = [
    { label: 'Dataset Min', value: refStats.dataset_min, color: '#6F807B' },
    { label: 'Dataset Q1 (25%)', value: refStats.dataset_q1, color: '#54D6E8' },
    { label: 'Dataset Median', value: refStats.dataset_median, color: '#54D6E8' },
    { label: 'Dataset Mean', value: refStats.dataset_mean, color: '#B8F36B' },
    { label: 'Your Estimate', value: predicted, color: '#16C784' },
    { label: 'Dataset Q3 (75%)', value: refStats.dataset_q3, color: '#54D6E8' },
  ]

  const diffSign = refStats.difference_from_dataset_mean >= 0 ? '+' : ''
  const percentileLabel = formatOrdinal(refStats.percentile_in_dataset)
  const isLinearContrib = contribMethod === 'exact_linear_decomposition'
  const showRegression = activeTab === 'all' || activeTab === 'regression'
  const showClassification = activeTab === 'all' || activeTab === 'classification'
  const showClustering = activeTab === 'all' || activeTab === 'clustering'

  return (
    <div className="container" style={{ paddingBottom: '72px' }}>
      <section className="page-hero">
        <div className="eyebrow">
          <CheckCircle2 size={14} color="#16C784" />
          Prediction Status: {status.toUpperCase()} · Model v{modelVersion}
        </div>
        <h1>Your Three-Approach Carbon Analysis</h1>
        <p>
          One validated lifestyle submission evaluated independently across Supervised Regression, Supervised Emission Classification, and Unsupervised K-Means Clustering.
        </p>

        <div className="domain-tabs" role="tablist" aria-label="ML output views" style={{ marginTop: '20px', marginBottom: 0 }}>
          {[
            { id: 'all', label: 'All 3 ML Outputs' },
            { id: 'regression', label: '1. Regression' },
            { id: 'classification', label: '2. Classification' },
            { id: 'clustering', label: '3. Clustering' },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              className={`domain-tab ${activeTab === tab.id ? 'active' : ''}`}
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </section>

      {/* HERO RESULT PANEL (REGRESSION) */}
      {showRegression && (
        <section className="results-hero">
        <EmissionGauge
          value={predicted}
          datasetMax={refStats.dataset_max}
          datasetMean={refStats.dataset_mean}
        />

        <div>
          <span className="badge badge-emerald" style={{ marginBottom: '12px' }}>
            Predicted by {selectedModel}
          </span>
          <h2 style={{ fontSize: '1.65rem', marginBottom: '10px' }}>
            Estimated Carbon Emission:{' '}
            <span className="tabular" style={{ color: 'var(--emerald)' }}>
              {predicted.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}{' '}
              {result.prediction?.unit || 'units'}
            </span>
          </h2>
          <p style={{ fontSize: '0.8rem', color: 'var(--text-dim)', marginTop: '-2px', marginBottom: '10px' }}>
            
          </p>
          <p style={{ color: 'var(--text-muted)', lineHeight: 1.65 }}>
            {' '}
            <strong className="tabular" style={{ color: 'var(--cyan)' }}>
              {percentileLabel} percentile ({refStats.percentile_in_dataset}%)
            </strong>{' '}
            of dataset records ({diffSign}
            {refStats.difference_from_dataset_mean.toLocaleString('en-US', {
              minimumFractionDigits: 2,
              maximumFractionDigits: 2,
            })}{' '}
            relative to the dataset mean of {refStats.dataset_mean.toLocaleString('en-US')}).
          </p>

          <div className="results-meta-grid">
            <div className="meta-tile">
              <small>Selected Algorithm</small>
              <strong style={{ color: 'var(--emerald)' }}>{selectedModel}</strong>
            </div>
            <div className="meta-tile">
              <small>Dataset Reference Median</small>
              <strong className="tabular">{refStats.dataset_median.toLocaleString('en-US')}</strong>
            </div>
            <div className="meta-tile">
              <small>Dataset Position (Reference Only)</small>
              <strong className="tabular">{percentileLabel} Percentile</strong>
            </div>
          </div>

          <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap', marginTop: '24px' }}>
            <Link to="/predict" className="btn btn-primary">
              <ArrowLeft size={16} />
              Calculate Again
            </Link>
            <Link to="/analytics" className="btn btn-secondary">
              <BarChart3 size={16} />
              Explore Analytics
            </Link>
          </div>
        </div>
      </section>
      )}

      {/* OUTPUT 2 (CLASSIFICATION) & OUTPUT 3 (LIFESTYLE IDENTITY) */}
      {((showClassification && classification) || (showClustering && clustering)) && (
        <section
          className="ml-output-grid"
          style={
            activeTab === 'classification' || activeTab === 'clustering'
              ? { gridTemplateColumns: '1fr' }
              : undefined
          }
          aria-label="Classification and lifestyle profile outputs"
        >
          {showClassification && classification && (
            <div className="panel-box" style={{ marginBottom: 0 }}>
              <div className="panel-header" style={{ marginBottom: '14px' }}>
                <div>
                  <div className="eyebrow" style={{ marginBottom: '6px' }}>
                    <Layers size={14} color="#54D6E8" />
                    Emission Classification
                  </div>
                  <h3>Your Emission Category</h3>
                </div>
                <span className={`badge ${clsStyle.badgeClass}`} style={{ fontSize: '0.8rem', padding: '5px 12px' }}>
                  {classification.category.toUpperCase()}
                </span>
              </div>

              <p style={{ color: 'var(--text-primary)', fontSize: '0.92rem', lineHeight: 1.65, marginBottom: '10px' }}>
                {getCategoryMeaning(classification.category)}
              </p>

              <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', lineHeight: 1.65, margin: 0 }}>
                
                <strong className="tabular">{classification.thresholds.low_max.toLocaleString('en-US')} units</strong>, Moderate ≤{' '}
                <strong className="tabular">{classification.thresholds.moderate_max.toLocaleString('en-US')} units</strong>.
              </p>

              <div className="results-meta-grid" style={{ gridTemplateColumns: 'repeat(2, 1fr)', marginTop: '14px' }}>
                <div className="meta-tile">
                  <small>Classifier Prediction</small>
                  <strong style={{ color: clsStyle.textColor }}>{classification.category}</strong>
                </div>
                <div className="meta-tile">
                  <small>Regression Implied Tier</small>
                  <strong style={{ color: 'var(--cyan)' }}>{classification.regression_implied_category}</strong>
                </div>
              </div>

              {classification.probabilities && (
                <div className="prob-list" aria-label="Class probability breakdown">
                  {Object.entries(classification.probabilities).map(([label, prob]) => {
                    const st = getCategoryStyle(label)
                    const pct = Math.round(Number(prob) * 1000) / 10
                    return (
                      <div key={label} className="prob-row">
                        <span style={{ color: label === classification.category ? 'var(--text-primary)' : 'var(--text-muted)', fontWeight: label === classification.category ? 600 : 400 }}>
                          {label}
                        </span>
                        <div className="prob-track">
                          <div className="prob-fill" style={{ width: `${Math.min(100, pct)}%`, background: st.barColor }} />
                        </div>
                        <strong className="tabular" style={{ textAlign: 'right', color: st.textColor }}>
                          {pct.toFixed(1)}%
                        </strong>
                      </div>
                    )
                  })}
                </div>
              )}

              <div
                className={`alert-banner ${classification.agrees_with_regression ? 'info' : 'warning'}`}
                style={
                  classification.agrees_with_regression
                    ? {
                        marginTop: '16px',
                        marginBottom: 0,
                        fontSize: '0.84rem',
                        background: 'var(--cyan-soft)',
                        border: '1px solid var(--border-accent)',
                        color: '#dff7fb',
                      }
                    : { marginTop: '16px', marginBottom: 0, fontSize: '0.84rem' }
                }
              >
                <Info size={17} style={{ flexShrink: 0, marginTop: '2px' }} />
                <span>{classification.agreement_note}</span>
              </div>

              <p style={{ fontSize: '0.78rem', color: 'var(--text-dim)', marginTop: '14px', marginBottom: 0, lineHeight: 1.55 }}>
                {classification.threshold_note}
              </p>
            </div>
          )}

          {showClustering && clustering && (
            <div className="panel-box" style={{ marginBottom: 0 }}>
              <div className="panel-header" style={{ marginBottom: '14px' }}>
                <div>
                  <div className="eyebrow" style={{ marginBottom: '6px' }}>
                    <Compass size={14} color="#16C784" />
                    Your Lifestyle Profile · Cluster #{clustering.cluster_id}
                  </div>
                  <h3 style={{ color: 'var(--emerald)' }}>{clustering.cluster_name}</h3>
                </div>
                <span className="lifestyle-badge-icon" aria-hidden="true">
                  <Compass size={20} color="#16C784" />
                </span>
              </div>

              <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', lineHeight: 1.65, margin: 0 }}>
                {clustering.description}
              </p>

              <div className="results-meta-grid" style={{ gridTemplateColumns: 'repeat(2, 1fr)', marginTop: '16px' }}>
                <div className="meta-tile">
                  <small>Cluster Population Share</small>
                  <strong className="tabular" style={{ color: 'var(--cyan)' }}>
                    {clustering.population_percentage}% of dataset
                  </strong>
                </div>
                <div className="meta-tile">
                  <small>Group Average Emission</small>
                  <strong className="tabular" style={{ color: 'var(--lime)' }}>
                    {Number(clustering.average_emission).toLocaleString('en-US', {
                      minimumFractionDigits: 2,
                      maximumFractionDigits: 2,
                    })}{' '}
                    units
                  </strong>
                </div>
              </div>

              {clustering.distinguishing_characteristics?.length > 0 && (
                <div style={{ marginTop: '14px' }}>
                  <div style={{ fontSize: '0.76rem', textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--text-dim)', marginBottom: '8px' }}>
                    Cluster Characteristics
                  </div>
                  <div className="feature-chip-grid" style={{ marginTop: 0 }}>
                    {clustering.distinguishing_characteristics.slice(0, 3).map((item, idx) => (
                      <span key={idx} className="feature-chip" style={{ fontSize: '0.78rem' }}>
                        {item}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {clustering.user_vs_cluster?.length > 0 && (
                <div style={{ marginTop: '16px' }}>
                  <div style={{ fontSize: '0.76rem', textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--text-dim)', marginBottom: '8px' }}>
                    Your Lifestyle vs Assigned Cluster Profile
                  </div>
                  <div className="table-wrap">
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Dimension</th>
                          <th>Your Input</th>
                          <th>Cluster Profile</th>
                        </tr>
                      </thead>
                      <tbody>
                        {clustering.user_vs_cluster.map((row) => (
                          <tr key={row.metric}>
                            <td style={{ fontWeight: 600 }}>{row.metric}</td>
                            <td style={{ color: 'var(--emerald)' }}>{row.user_value}</td>
                            <td style={{ color: 'var(--text-muted)' }}>{row.cluster_value}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {clustering.cluster_distribution?.length > 0 && (
                <div style={{ marginTop: '18px' }}>
                  <div style={{ fontSize: '0.76rem', textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--text-dim)', marginBottom: '8px' }}>
                    Dataset Lifestyle Cluster Distribution (Population %)
                  </div>
                  <div style={{ width: '100%', height: '210px' }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={clustering.cluster_distribution} margin={{ top: 8, right: 16, left: 18, bottom: 34 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                        <XAxis dataKey="cluster_name" stroke="#9BAAA5" fontSize={10} interval={0} angle={-14} textAnchor="end" height={58} />
                        <YAxis stroke="#9BAAA5" fontSize={10.5} unit="%" />
                        <Tooltip
                          contentStyle={{
                            background: '#080F16',
                            border: '1px solid rgba(84,214,232,0.3)',
                            borderRadius: '8px',
                            color: '#F4F7F5',
                          }}
                          formatter={(val, _n, props) => [
                            `${val}% (Avg ${Number(props?.payload?.mean_emission || 0).toLocaleString('en-US')} units)`,
                            'Population Share',
                          ]}
                        />
                        <Bar dataKey="population_percentage" isAnimationActive={false} radius={[4, 4, 0, 0]}>
                          {clustering.cluster_distribution.map((entry) => (
                            <Cell
                              key={entry.cluster_id}
                              fill={entry.cluster_id === clustering.cluster_id ? '#B8F36B' : entry.color || '#16C784'}
                            />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              <p style={{ fontSize: '0.78rem', color: 'var(--text-dim)', marginTop: '12px', marginBottom: 0, lineHeight: 1.5 }}>
                Assigned by unsupervised K-Means purely from the 19 lifestyle inputs (excluding CarbonEmission); observed group emission reflects statistical association, not causation.
              </p>
            </div>
          )}
        </section>
      )}

      {/* REGRESSION DETAILS: FEATURE BREAKDOWN + DATASET REFERENCE + RECOMMENDATIONS + SUBMITTED INPUTS */}
      {showRegression && (
        <>
          {topContributions.length > 0 ? (
            <>
              <div className="two-col-grid">
                <div className="panel-box" style={{ marginBottom: 0 }}>
                  <div className="panel-header">
                    <div>
                      <h3>{isLinearContrib ? 'Model Feature Contribution Breakdown' : 'Model Feature Importance Breakdown'}</h3>
                      <p>{contribNote}</p>
                    </div>
                    <span className="badge badge-cyan">{contribMethod}</span>
                  </div>
                  <div style={{ width: '100%', height: '330px' }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={topContributions} layout="vertical" margin={{ top: 6, right: 24, left: 10, bottom: 6 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                        <XAxis type="number" stroke="#9BAAA5" fontSize={11} unit={isLinearContrib ? '' : '%'} />
                        <YAxis type="category" dataKey="name" width={175} stroke="#E2ECE9" fontSize={11} />
                        {isLinearContrib && <ReferenceLine x={0} stroke="#9BAAA5" />}
                        <Tooltip
                          contentStyle={{
                            background: '#080F16',
                            border: '1px solid rgba(84,214,232,0.3)',
                            borderRadius: '8px',
                            color: '#F4F7F5',
                          }}
                          formatter={(val, _name, props) => [
                            isLinearContrib
                              ? `${Number(val) >= 0 ? '+' : ''}${Number(val).toFixed(2)} (Submitted: ${props?.payload?.submitted})`
                              : `${Number(val).toFixed(2)}% weight (Submitted: ${props?.payload?.submitted})`,
                            isLinearContrib ? 'Contribution vs Train Mean' : 'Split Importance',
                          ]}
                        />
                        <Bar dataKey="contribution" isAnimationActive={false} radius={[0, 4, 4, 0]}>
                          {topContributions.map((entry, idx) => (
                            <Cell key={idx} fill={entry.contribution >= 0 ? (isLinearContrib ? '#B8F36B' : '#16C784') : '#16C784'} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="panel-box" style={{ marginBottom: 0 }}>
                  <div className="panel-header">
                    <div>
                      <h3>Dataset Reference Context</h3>
                      <p>{refStats.note}</p>
                    </div>
                  </div>

                  <div style={{ width: '100%', height: '330px' }}>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={referenceBars} margin={{ top: 12, right: 20, left: 0, bottom: 16 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                        <XAxis dataKey="label" stroke="#9BAAA5" fontSize={11} interval={0} angle={-15} textAnchor="end" height={50} />
                        <YAxis stroke="#9BAAA5" fontSize={11} />
                        <Tooltip
                          contentStyle={{
                            background: '#080F16',
                            border: '1px solid rgba(84,214,232,0.3)',
                            borderRadius: '8px',
                            color: '#F4F7F5',
                          }}
                          formatter={(v) => [Number(v).toLocaleString('en-US'), 'CarbonEmission']}
                        />
                        <Bar dataKey="value" isAnimationActive={false} radius={[4, 4, 0, 0]}>
                          {referenceBars.map((entry, idx) => (
                            <Cell key={idx} fill={entry.color} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              <div className="panel-box" style={{ marginTop: '24px' }}>
                <div className="panel-header">
                  <div>
                    <h3>General Lifestyle Insights &amp; Voluntary Actions</h3>
                    <p>Educational awareness suggestions derived from model relationships—not prescriptive judgments.</p>
                  </div>
                  <Lightbulb size={22} color="#B8F36B" />
                </div>
                <div className="spec-list" style={{ marginTop: 0 }}>
                  {recommendations.map((tip, idx) => (
                    <div key={idx} className="spec-row">
                      <strong style={{ color: 'var(--lime)', minWidth: '24px' }}>0{idx + 1}</strong>
                      <span style={{ color: 'var(--text-primary)' }}>{tip}</span>
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <div className="two-col-grid" style={{ marginBottom: '24px' }}>
              <div className="panel-box" style={{ marginBottom: 0 }}>
                <div className="panel-header">
                  <div>
                    <h3>Dataset Reference Context</h3>
                    <p>{refStats.note}</p>
                  </div>
                </div>
                <div style={{ width: '100%', height: '310px' }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={referenceBars} margin={{ top: 12, right: 20, left: 0, bottom: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(244,247,245,0.08)" />
                      <XAxis dataKey="label" stroke="#9BAAA5" fontSize={11} interval={0} angle={-15} textAnchor="end" height={50} />
                      <YAxis stroke="#9BAAA5" fontSize={11} />
                      <Tooltip
                        contentStyle={{
                          background: '#080F16',
                          border: '1px solid rgba(84,214,232,0.3)',
                          borderRadius: '8px',
                          color: '#F4F7F5',
                        }}
                        formatter={(v) => [Number(v).toLocaleString('en-US'), 'CarbonEmission']}
                      />
                      <Bar dataKey="value" isAnimationActive={false} radius={[4, 4, 0, 0]}>
                        {referenceBars.map((entry, idx) => (
                          <Cell key={idx} fill={entry.color} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="panel-box" style={{ marginBottom: 0 }}>
                <div className="panel-header">
                  <div>
                    <h3>General Lifestyle Insights &amp; Voluntary Actions</h3>
                    <p>Educational awareness suggestions derived from model relationships—not prescriptive judgments.</p>
                  </div>
                  <Lightbulb size={22} color="#B8F36B" />
                </div>
                <div className="spec-list" style={{ marginTop: 0 }}>
                  {recommendations.map((tip, idx) => (
                    <div key={idx} className="spec-row">
                      <strong style={{ color: 'var(--lime)', minWidth: '24px' }}>0{idx + 1}</strong>
                      <span style={{ color: 'var(--text-primary)' }}>{tip}</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* SUBMITTED LIFESTYLE SUMMARY (EXPANDABLE) */}
          <div className="panel-box">
            <button
              type="button"
              className="accordion-trigger"
              style={{ padding: 0 }}
              onClick={() => setSummaryOpen((prev) => !prev)}
              aria-expanded={summaryOpen}
            >
              <span>Submitted Lifestyle Summary (19 Input Features)</span>
              {summaryOpen ? <ChevronUp size={20} /> : <ChevronDown size={20} />}
            </button>

            {summaryOpen && (
              <div className="table-wrap" style={{ marginTop: '18px' }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Dataset Feature</th>
                      <th>Submitted Value</th>
                      <th>{isLinearContrib ? 'Model Contribution vs Mean' : 'Model Importance Weight'}</th>
                    </tr>
                  </thead>
                  <tbody>
                    {contributions.map((item) => (
                      <tr key={item.feature}>
                        <td style={{ fontWeight: 600 }}>{item.feature}</td>
                        <td style={{ color: 'var(--text-muted)' }}>{item.submitted_value}</td>
                        <td
                          className="tabular"
                          style={{
                            color: isLinearContrib
                              ? item.contribution > 0.5
                                ? 'var(--lime)'
                                : item.contribution < -0.5
                                ? 'var(--emerald)'
                                : 'var(--text-muted)'
                              : item.contribution > 5
                              ? 'var(--emerald)'
                              : 'var(--text-muted)',
                            fontWeight: 600,
                          }}
                        >
                          {isLinearContrib
                            ? item.contribution > 0
                              ? `+${item.contribution.toFixed(2)}`
                              : item.contribution.toFixed(2)
                            : `${item.contribution.toFixed(2)}%`}
                        </td>
                      </tr>
                    ))}
                    {contributions.length === 0 &&
                      Object.entries(summary || {}).map(([k, v]) => (
                        <tr key={k}>
                          <td style={{ fontWeight: 600 }}>{k}</td>
                          <td style={{ color: 'var(--text-muted)' }}>{String(v)}</td>
                          <td>—</td>
                        </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}

      {/* MANDATORY DISCLAIMER */}
      <div className="alert-banner warning">
        <AlertTriangle size={20} style={{ flexShrink: 0, marginTop: '2px' }} />
        <div>
          <strong style={{ display: 'block', marginBottom: '4px' }}>Estimate &amp; Dataset Limitation Notice</strong>
          {disclaimer}
        </div>
      </div>
    </div>
  )
}
