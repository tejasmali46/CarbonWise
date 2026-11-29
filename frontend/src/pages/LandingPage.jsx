import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ArrowRight,
  BarChart3,
  Car,
  ChevronRight,
  Flame,
  Laptop,
  Leaf,
  Recycle,
  User,
} from 'lucide-react'
import { AnimatedCounter } from '../components/AnimatedCounter'
import { HeroTelemetryVisual } from '../components/HeroTelemetryVisual'
import { ScrollReveal } from '../components/ScrollReveal'
import { fetchModelInfo } from '../services/api'

const WORKFLOW_STEPS = [
  {
    num: '01',
    title: 'Multi-Step Lifestyle Capture',
    summary: 'Collects 19 validated predictors across personal habits, transport, household energy, waste, and digital usage.',
    detailTitle: 'Structured 5-Stage Behavioral Input',
    detailBody:
      'Instead of presenting 19 raw columns in a flat table, CarbonWise organizes lifestyle inputs into five intuitive steps with strict domain validation, multi-select appliance/recycling chips, and context-aware vehicle fuel handling.',
    tags: ['19 Input Features', 'Zero Negative Values', 'Structural Vehicle Guard'],
  },
  {
    num: '02',
    title: 'Leak-Free Scikit-learn Preprocessing',
    summary: 'Expands list-style features, assigns structural "Not Applicable" vehicle categories, scales numeric columns, and one-hot encodes categories.',
    detailTitle: 'Identical Pipeline for Training & Live Inference',
    detailBody:
      'Missing Vehicle Type entries (6,721 rows) correspond exclusively to public transit and walk/bicycle commuters. Our custom CarbonFeatureEngineer and ColumnTransformer run identically during 80/20 training and live FastAPI inference.',
    tags: ['StandardScaler', 'OneHotEncoder', 'ast.literal_eval Parsing'],
  },
  {
    num: '03',
    title: 'Six-Model Regression Benchmark',
    summary: 'Evaluates Linear Regression, Decision Tree, Random Forest, Tuned Random Forest, Extra Trees, and KNN on an independent 20% test split.',
    detailTitle: 'Empirical Model Selection over Complexity Bias',
    detailBody:
      'All six regressors are trained on identical 8,000-row training splits and compared with 5-fold cross-validation plus GridSearchCV tuning. Linear Regression achieved the strongest R² (0.9344) and lowest RMSE (261.23) on unseen records.',
    tags: ['80/20 Split (seed=42)', '5-Fold CV', 'GridSearchCV'],
  },
  {
    num: '04',
    title: 'Transparent Estimate & Decomposition',
    summary: 'Returns the predicted CarbonEmission alongside dataset reference context and additive driver breakdown.',
    detailTitle: 'Interpretable Drivers Without Fabricated Labels',
    detailBody:
      'For linear predictions, CarbonWise decomposes the exact contribution of each submitted factor relative to the training dataset mean—helping users inspect which habits push their estimate higher or lower without moralizing judgments.',
    tags: ['Exact Linear Decomposition', 'Dataset Reference Context', 'Awareness Tips'],
  },
]

const LIFESTYLE_DOMAINS = [
  {
    id: 'personal',
    label: 'Personal Lifestyle',
    icon: User,
    headline: 'Dietary patterns, body profile, and daily shower frequency',
    description:
      'Personal routine features capture baseline consumption patterns. In the 10,000-record dataset, omnivore diets average higher emissions (~2,389) than pescatarian, vegetarian, or vegan profiles (~2,216–2,243).',
    features: ['Body Type', 'Sex', 'Diet', 'How Often Shower'],
    statLabel: 'Diet Categories',
    statValue: '4 balanced groups',
  },
  {
    id: 'transport',
    label: 'Transportation',
    icon: Car,
    headline: 'Primary travel mode, vehicle fuel, monthly distance, and air travel',
    description:
      'Mobility is the single strongest linear driver of CarbonEmission in the dataset. Vehicle Monthly Distance Km alone correlates at r = 0.59, reinforced by fuel type (electric vs petrol/diesel) and air travel frequency.',
    features: ['Transport', 'Vehicle Type', 'Vehicle Monthly Distance Km', 'Frequency of Traveling by Air'],
    statLabel: 'Distance Correlation',
    statValue: 'r = 0.59',
  },
  {
    id: 'household',
    label: 'Household & Energy',
    icon: Flame,
    headline: 'Heating energy source, appliance efficiency, and cooking equipment',
    description:
      'Household energy choices expand list-style cooking combinations (Stove, Oven, Microwave, Grill, Airfryer) into binary indicators alongside heating fuel (electricity, natural gas, wood, coal) and energy efficiency adoption.',
    features: ['Heating Energy Source', 'Energy efficiency', 'Cooking_With'],
    statLabel: 'Cooking Flags',
    statValue: '5 binary indicators',
  },
  {
    id: 'waste',
    label: 'Consumption & Waste',
    icon: Recycle,
    headline: 'Grocery spending, new clothing purchases, waste volume, and recycling',
    description:
      'Monthly clothing purchases (r = 0.20) and weekly waste bag counts (r = 0.16) show measurable positive associations with CarbonEmission, while Paper, Plastic, Glass, and Metal recycling choices are tracked as binary habits.',
    features: ['Monthly Grocery Bill', 'How Many New Clothes Monthly', 'Waste Bag Size', 'Waste Bag Weekly Count', 'Recycling'],
    statLabel: 'Recycling Materials',
    statValue: '4 tracked streams',
  },
  {
    id: 'digital',
    label: 'Digital & Social',
    icon: Laptop,
    headline: 'Social frequency, daily TV/PC hours, and internet usage',
    description:
      'Digital screen hours show near-zero standalone correlation with CarbonEmission (r = 0.01–0.04) in this dataset, yet are retained across the full 19-feature vector to evaluate holistic lifestyle interactions.',
    features: ['Social Activity', 'How Long TV PC Daily Hour', 'How Long Internet Daily Hour'],
    statLabel: 'Daily Screen Range',
    statValue: '0 – 24 hrs/day',
  },
]

export function LandingPage() {
  const [modelInfo, setModelInfo] = useState(null)
  const [activeStep, setActiveStep] = useState(0)
  const [activeDomain, setActiveDomain] = useState('transport')

  useEffect(() => {
    fetchModelInfo().then(setModelInfo).catch(() => {})
  }, [])

  const currentStep = WORKFLOW_STEPS[activeStep]
  const currentDomain = LIFESTYLE_DOMAINS.find((d) => d.id === activeDomain) || LIFESTYLE_DOMAINS[1]

  const rowsCount = modelInfo?.dataset_shape?.rows ?? 10000
  const featureCount = modelInfo?.input_feature_count ?? 19
  const modelsCount = modelInfo?.models_evaluated ?? 6
  const r2Score = modelInfo?.selected_model_metrics?.R2 ?? 0.9344

  return (
    <div>
      {/* HERO */}
      <section className="hero-section">
        <div className="container hero-grid">
          <div>
            <div className="eyebrow">
              <span className="eyebrow-bar" />
              Supervised Machine Learning Regression Platform
            </div>
            <h1 className="hero-title">
              Your Lifestyle.
              <br />
              <span className="accent-line">Your Footprint.</span>
              <br />
              Your Planet.
            </h1>
            <p className="hero-subtitle">
              Discover the environmental impact of your everyday choices with machine learning-powered carbon footprint prediction.
            </p>
            <div className="hero-cta-row">
              <Link to="/predict" className="btn btn-primary btn-lg">
                Calculate My Footprint
                <ArrowRight size={18} />
              </Link>
              <Link to="/analytics" className="btn btn-secondary btn-lg">
                <BarChart3 size={18} />
                Explore Insights
              </Link>
            </div>
            <div className="hero-footnote">
              <span>
                <strong>10,000</strong> lifestyle records
              </span>
              <span>
                <strong>19</strong> behavioral predictors
              </span>
              <span>
                <strong>6</strong> regression models benchmarked
              </span>
            </div>
          </div>

          <HeroTelemetryVisual modelInfo={modelInfo} />
        </div>
      </section>

      {/* TELEMETRY STRIP */}
      <section className="metric-band">
        <div className="container metric-band-grid">
          <div className="metric-band-cell">
            <div className="metric-band-num emerald">
              <AnimatedCounter value={rowsCount} />
            </div>
            <div className="metric-band-label">Verified CSV Lifestyle Records</div>
          </div>
          <div className="metric-band-cell">
            <div className="metric-band-num">
              <AnimatedCounter value={featureCount} />
            </div>
            <div className="metric-band-label">Input Lifestyle Predictors</div>
          </div>
          <div className="metric-band-cell">
            <div className="metric-band-num lime">
              <AnimatedCounter value={modelsCount} />
            </div>
            <div className="metric-band-label">Regression Algorithms Evaluated</div>
          </div>
          <div className="metric-band-cell">
            <div className="metric-band-num cyan">
              <AnimatedCounter value={r2Score} decimals={4} />
            </div>
            <div className="metric-band-label">Hold-Out Test R² Score ({modelInfo?.selected_model || 'Linear Regression'})</div>
          </div>
        </div>
      </section>

      {/* HOW CARBONWISE WORKS */}
      <section className="section">
        <div className="container">
          <ScrollReveal>
            <div className="section-header">
              <div className="eyebrow">
                <span className="eyebrow-bar" />
                End-to-End Architecture
              </div>
              <h2 className="section-title">How CarbonWise Predicts Emissions</h2>
              <p className="section-lead">
                Every prediction flows from a structured 5-step React questionnaire into a FastAPI endpoint backed by a serialized Scikit-learn regression pipeline—never hardcoded formulas.
              </p>
            </div>
          </ScrollReveal>

          <div className="workflow-split">
            <div className="workflow-rail">
              {WORKFLOW_STEPS.map((step, index) => (
                <div
                  key={step.num}
                  role="button"
                  tabIndex={0}
                  className={`workflow-step ${activeStep === index ? 'active' : ''}`}
                  onClick={() => setActiveStep(index)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault()
                      setActiveStep(index)
                    }
                  }}
                >
                  <div className="workflow-num">{step.num}</div>
                  <div>
                    <h3>{step.title}</h3>
                    <p>{step.summary}</p>
                  </div>
                </div>
              ))}
            </div>

            <div className="workflow-detail-box">
              <div className="eyebrow" style={{ marginBottom: '10px' }}>
                Stage {currentStep.num} Deep Dive
              </div>
              <h3 style={{ fontSize: '1.4rem', marginBottom: '14px' }}>{currentStep.detailTitle}</h3>
              <p style={{ color: 'var(--text-muted)', marginBottom: '22px', lineHeight: 1.7 }}>
                {currentStep.detailBody}
              </p>
              <div className="feature-chip-grid">
                {currentStep.tags.map((tag) => (
                  <span key={tag} className="feature-chip">
                    {tag}
                  </span>
                ))}
              </div>
              <div style={{ marginTop: '26px', paddingTop: '20px', borderTop: '1px solid var(--border-subtle)' }}>
                <Link to="/predict" className="btn btn-primary btn-sm">
                  Try the 5-Step Predictor
                  <ChevronRight size={16} />
                </Link>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* LIFESTYLE FACTORS CONSIDERED */}
      <section className="section section-alt">
        <div className="container">
          <ScrollReveal>
            <div className="section-header">
              <div className="eyebrow">
                <span className="eyebrow-bar" />
                19 Lifestyle Predictors
              </div>
              <h2 className="section-title">Five Behavioral Domains Modeled Together</h2>
              <p className="section-lead">
                Inspect how the 19 exact features from the Carbon Emission dataset map across daily life. Select a domain below to explore its predictors.
              </p>
            </div>
          </ScrollReveal>

          <div className="domain-tabs" role="tablist" aria-label="Lifestyle domains">
            {LIFESTYLE_DOMAINS.map((domain) => {
              const Icon = domain.icon
              return (
                <button
                  key={domain.id}
                  type="button"
                  role="tab"
                  aria-selected={activeDomain === domain.id}
                  className={`domain-tab ${activeDomain === domain.id ? 'active' : ''}`}
                  onClick={() => setActiveDomain(domain.id)}
                >
                  <Icon size={16} />
                  {domain.label}
                </button>
              )
            })}
          </div>

          <div className="domain-panel">
            <div>
              <span className="badge badge-cyan" style={{ marginBottom: '12px' }}>
                {currentDomain.label}
              </span>
              <h3 style={{ fontSize: '1.38rem', marginBottom: '12px' }}>{currentDomain.headline}</h3>
              <p style={{ color: 'var(--text-muted)', lineHeight: 1.7 }}>{currentDomain.description}</p>
            </div>

            <div style={{ borderLeft: '1px solid var(--border-subtle)', paddingLeft: '24px' }}>
              <div style={{ fontSize: '0.78rem', textTransform: 'uppercase', letterSpacing: '0.08em', color: 'var(--text-dim)' }}>
                {currentDomain.statLabel}
              </div>
              <div style={{ fontSize: '1.5rem', fontWeight: 700, fontFamily: 'var(--font-display)', color: 'var(--lime)', marginTop: '4px', marginBottom: '18px' }}>
                {currentDomain.statValue}
              </div>
              <div style={{ fontSize: '0.84rem', color: 'var(--text-muted)', fontWeight: 600 }}>
                Exact Dataset Columns:
              </div>
              <div className="feature-chip-grid">
                {currentDomain.features.map((feat) => (
                  <span key={feat} className="feature-chip">
                    {feat}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ENVIRONMENTAL AWARENESS & FINAL CTA */}
      <section className="cta-band">
        <div className="container cta-band-inner">
          <div style={{ maxWidth: '640px' }}>
            <div className="eyebrow">
              <Leaf size={14} color="#B8F36B" />
              Awareness &amp; Voluntary Action
            </div>
            <h2 className="section-title" style={{ marginBottom: '10px' }}>
              Understand Your Impact. Predict Your Footprint. Build a Greener Future.
            </h2>
            <p style={{ color: 'var(--text-muted)' }}>
              Machine learning helps turn abstract daily routines—commute distance, heating source, flight frequency, and consumption—into clear, actionable awareness without judgment.
            </p>
          </div>
          <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap' }}>
            <Link to="/predict" className="btn btn-primary btn-lg">
              Start Lifestyle Assessment
              <ArrowRight size={18} />
            </Link>
            <Link to="/about" className="btn btn-secondary btn-lg">
              About CarbonWise
            </Link>
          </div>
        </div>
      </section>
    </div>
  )
}
