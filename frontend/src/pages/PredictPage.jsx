import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import {
  AlertCircle,
  ArrowLeft,
  ArrowRight,
  Check,
  Info,
  Loader2,
  RotateCcw,
  Sparkles,
} from 'lucide-react'
import {
  DATASET_OPTIONS,
  INITIAL_FORM_STATE,
  PREDICTOR_STEPS,
  SAMPLE_PROFILES,
} from '../config/projectConfig'
import { predictCarbonFootprint } from '../services/api'

function validateStep(stepNumber, form) {
  const errors = {}

  if (stepNumber === 1) {
    if (!form['Body Type']) errors['Body Type'] = 'Select a body type.'
    if (!form.Sex) errors.Sex = 'Select sex.'
    if (!form.Diet) errors.Diet = 'Select a diet preference.'
    if (!form['How Often Shower']) errors['How Often Shower'] = 'Select shower frequency.'
  }

  if (stepNumber === 2) {
    if (!form.Transport) errors.Transport = 'Select a transport mode.'
    if (form.Transport === 'private') {
      if (!form['Vehicle Type'] || form['Vehicle Type'] === 'Not Applicable') {
        errors['Vehicle Type'] = 'Select a fuel type for private vehicle usage.'
      }
    }
    const dist = Number(form['Vehicle Monthly Distance Km'])
    if (form['Vehicle Monthly Distance Km'] === '' || Number.isNaN(dist) || dist < 0) {
      errors['Vehicle Monthly Distance Km'] = 'Distance cannot be negative.'
    } else if (dist > 50000) {
      errors['Vehicle Monthly Distance Km'] = 'Distance must be 50,000 km or less.'
    }
    if (!form['Frequency of Traveling by Air']) {
      errors['Frequency of Traveling by Air'] = 'Select air travel frequency.'
    }
  }

  if (stepNumber === 3) {
    if (!form['Heating Energy Source']) errors['Heating Energy Source'] = 'Select heating energy source.'
    if (!form['Energy efficiency']) errors['Energy efficiency'] = 'Select energy efficiency status.'
  }

  if (stepNumber === 4) {
    const grocery = Number(form['Monthly Grocery Bill'])
    if (form['Monthly Grocery Bill'] === '' || Number.isNaN(grocery) || grocery < 0) {
      errors['Monthly Grocery Bill'] = 'Monthly grocery bill cannot be negative.'
    } else if (grocery > 5000) {
      errors['Monthly Grocery Bill'] = 'Monthly grocery bill must be 5,000 or less.'
    }

    const clothes = Number(form['How Many New Clothes Monthly'])
    if (form['How Many New Clothes Monthly'] === '' || Number.isNaN(clothes) || clothes < 0) {
      errors['How Many New Clothes Monthly'] = 'Monthly new clothes count cannot be negative.'
    } else if (clothes > 200) {
      errors['How Many New Clothes Monthly'] = 'New clothes count must be 200 or less.'
    }

    if (!form['Waste Bag Size']) errors['Waste Bag Size'] = 'Select waste bag size.'

    const wasteCount = Number(form['Waste Bag Weekly Count'])
    if (form['Waste Bag Weekly Count'] === '' || Number.isNaN(wasteCount) || wasteCount < 0) {
      errors['Waste Bag Weekly Count'] = 'Weekly waste bag count cannot be negative.'
    } else if (wasteCount > 100) {
      errors['Waste Bag Weekly Count'] = 'Weekly waste bag count must be 100 or less.'
    }
  }

  if (stepNumber === 5) {
    if (!form['Social Activity']) errors['Social Activity'] = 'Select social activity frequency.'

    const tvHours = Number(form['How Long TV PC Daily Hour'])
    if (form['How Long TV PC Daily Hour'] === '' || Number.isNaN(tvHours) || tvHours < 0 || tvHours > 24) {
      errors['How Long TV PC Daily Hour'] = 'Daily TV/PC hours must be between 0 and 24.'
    }

    const netHours = Number(form['How Long Internet Daily Hour'])
    if (
      form['How Long Internet Daily Hour'] === '' ||
      Number.isNaN(netHours) ||
      netHours < 0 ||
      netHours > 24
    ) {
      errors['How Long Internet Daily Hour'] = 'Daily internet hours must be between 0 and 24.'
    }
  }

  return errors
}

export function PredictPage() {
  const navigate = useNavigate()
  const [step, setStep] = useState(1)
  const [form, setForm] = useState(INITIAL_FORM_STATE)
  const [errors, setErrors] = useState({})
  const [apiError, setApiError] = useState('')
  const [submitting, setSubmitting] = useState(false)

  const currentStepMeta = PREDICTOR_STEPS[step - 1]
  const progressPct = Math.round((step / PREDICTOR_STEPS.length) * 100)

  const updateField = (key, value) => {
    setForm((prev) => {
      const next = { ...prev, [key]: value }
      if (key === 'Transport') {
        if (value !== 'private') {
          next['Vehicle Type'] = 'Not Applicable'
          if (value === 'walk/bicycle' && Number(prev['Vehicle Monthly Distance Km']) > 300) {
            next['Vehicle Monthly Distance Km'] = 50
          } else if (value === 'public' && Number(prev['Vehicle Monthly Distance Km']) > 3000) {
            next['Vehicle Monthly Distance Km'] = 900
          }
        } else if (prev['Vehicle Type'] === 'Not Applicable' || !prev['Vehicle Type']) {
          next['Vehicle Type'] = 'petrol'
        }
      }
      return next
    })
    setErrors((prev) => {
      if (!prev[key]) return prev
      const copy = { ...prev }
      delete copy[key]
      return copy
    })
    setApiError('')
  }

  const toggleMultiItem = (key, item) => {
    setForm((prev) => {
      const current = Array.isArray(prev[key]) ? prev[key] : []
      const exists = current.includes(item)
      return {
        ...prev,
        [key]: exists ? current.filter((v) => v !== item) : [...current, item],
      }
    })
  }

  const handleNext = () => {
    const stepErrors = validateStep(step, form)
    if (Object.keys(stepErrors).length > 0) {
      setErrors(stepErrors)
      return
    }
    setErrors({})
    setStep((s) => Math.min(PREDICTOR_STEPS.length, s + 1))
  }

  const handlePrev = () => {
    setErrors({})
    setStep((s) => Math.max(1, s - 1))
  }

  const handleReset = () => {
    setForm(INITIAL_FORM_STATE)
    setErrors({})
    setApiError('')
    setStep(1)
  }

  const applyPreset = (preset) => {
    setForm(preset.values)
    setErrors({})
    setApiError('')
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (step < PREDICTOR_STEPS.length) {
      handleNext()
      return
    }
    // Validate all 5 steps before sending to FastAPI
    let allErrors = {}
    for (let s = 1; s <= PREDICTOR_STEPS.length; s += 1) {
      const stepErr = validateStep(s, form)
      if (Object.keys(stepErr).length > 0 && Object.keys(allErrors).length === 0) {
        setStep(s)
      }
      allErrors = { ...allErrors, ...stepErr }
    }
    if (Object.keys(allErrors).length > 0) {
      setErrors(allErrors)
      return
    }

    setSubmitting(true)
    setApiError('')
    try {
      const payload = {
        ...form,
        'Monthly Grocery Bill': Number(form['Monthly Grocery Bill']),
        'Vehicle Monthly Distance Km': Number(form['Vehicle Monthly Distance Km']),
        'Waste Bag Weekly Count': Number(form['Waste Bag Weekly Count']),
        'How Long TV PC Daily Hour': Number(form['How Long TV PC Daily Hour']),
        'How Many New Clothes Monthly': Number(form['How Many New Clothes Monthly']),
        'How Long Internet Daily Hour': Number(form['How Long Internet Daily Hour']),
        'Vehicle Type': form.Transport === 'private' ? form['Vehicle Type'] : 'Not Applicable',
      }
      const result = await predictCarbonFootprint(payload)
      sessionStorage.setItem('carbonwise_last_result', JSON.stringify(result))
      navigate('/results', { state: { result } })
    } catch (err) {
      setApiError(err.message || 'Prediction request failed.')
    } finally {
      setSubmitting(false)
    }
  }

  const isPrivate = form.Transport === 'private'

  return (
    <div>
      <section className="page-hero">
        <div className="container">
          <div className="eyebrow">
            <span className="eyebrow-bar" />
            Interactive Lifestyle Questionnaire
          </div>
          <h1>Carbon Footprint Predictor</h1>
          <p>
            
          </p>
        </div>
      </section>

      <div className="container predictor-layout">
        {/* LEFT STEPPER RAIL */}
        <aside className="stepper-rail" aria-label="Questionnaire progress">
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
            <span>Step {step} of {PREDICTOR_STEPS.length}</span>
            <strong className="tabular" style={{ color: 'var(--emerald)' }}>{progressPct}%</strong>
          </div>
          <div className="progress-track" role="progressbar" aria-valuenow={progressPct} aria-valuemin={0} aria-valuemax={100}>
            <div className="progress-fill" style={{ width: `${progressPct}%` }} />
          </div>

          <div className="step-nav-list">
            {PREDICTOR_STEPS.map((item) => {
              const isActive = item.id === step
              const isCompleted = item.id < step
              return (
                <button
                  key={item.id}
                  type="button"
                  className={`step-nav-item ${isActive ? 'active' : ''} ${isCompleted ? 'completed' : ''}`}
                  onClick={() => {
                    if (item.id <= step) {
                      setErrors({})
                      setStep(item.id)
                    } else {
                      const err = validateStep(step, form)
                      if (Object.keys(err).length === 0) {
                        setErrors({})
                        setStep(item.id)
                      } else {
                        setErrors(err)
                      }
                    }
                  }}
                >
                  <span className="step-nav-badge">
                    {isCompleted ? <Check size={13} /> : item.id}
                  </span>
                  <span>
                    <strong style={{ display: 'block', fontSize: '0.9rem' }}>{item.title}</strong>
                    <span style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>{item.subtitle}</span>
                  </span>
                </button>
              )
            })}
          </div>

          <div className="preset-box">
            <div style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--cyan)', textTransform: 'uppercase', letterSpacing: '0.06em' }}>
              Quick Demo Presets
            </div>
            {SAMPLE_PROFILES.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className="preset-btn"
                onClick={() => applyPreset(preset)}
              >
                <strong style={{ fontSize: '0.85rem' }}>{preset.label}</strong>
                <small>{preset.description}</small>
              </button>
            ))}
          </div>
        </aside>

        {/* MAIN FORM PANEL */}
        <form className="form-panel" onSubmit={handleSubmit} noValidate>
          <div className="form-step-header">
            <div className="eyebrow" style={{ marginBottom: '8px' }}>
              Step {currentStepMeta.id} · {currentStepMeta.title}
            </div>
            <h2>{currentStepMeta.title}</h2>
            <p>{currentStepMeta.subtitle}</p>
          </div>

          {apiError && (
            <div className="alert-banner error" role="alert">
              <AlertCircle size={18} style={{ flexShrink: 0, marginTop: '2px' }} />
              <div>{apiError}</div>
            </div>
          )}

          {/* STEP 1: PERSONAL LIFESTYLE */}
          {step === 1 && (
            <div className="field-grid">
              <div>
                <div className="field-label">
                  Body Type <span className="hint">Dataset category</span>
                </div>
                <div className="segmented-group">
                  {DATASET_OPTIONS.bodyTypes.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`seg-btn ${form['Body Type'] === opt.value ? 'selected' : ''}`}
                      onClick={() => updateField('Body Type', opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                {errors['Body Type'] && <div className="field-error">{errors['Body Type']}</div>}
              </div>

              <div>
                <div className="field-label">
                  Sex <span className="hint">Binary dataset field</span>
                </div>
                <div className="segmented-group">
                  {DATASET_OPTIONS.sexes.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`seg-btn ${form.Sex === opt.value ? 'selected' : ''}`}
                      onClick={() => updateField('Sex', opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                {errors.Sex && <div className="field-error">{errors.Sex}</div>}
              </div>

              <div className="field-full">
                <div className="field-label">
                  Diet <span className="hint">Primary dietary pattern</span>
                </div>
                <div className="option-grid-2">
                  {DATASET_OPTIONS.diets.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`option-card-btn ${form.Diet === opt.value ? 'selected' : ''}`}
                      onClick={() => updateField('Diet', opt.value)}
                    >
                      <strong>{opt.label}</strong>
                      <small>{opt.hint}</small>
                    </button>
                  ))}
                </div>
                {errors.Diet && <div className="field-error">{errors.Diet}</div>}
              </div>

              <div className="field-full">
                <div className="field-label">
                  How Often Shower <span className="hint">Daily water &amp; heating routine</span>
                </div>
                <div className="segmented-group">
                  {DATASET_OPTIONS.showers.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`seg-btn ${form['How Often Shower'] === opt.value ? 'selected' : ''}`}
                      onClick={() => updateField('How Often Shower', opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                {errors['How Often Shower'] && <div className="field-error">{errors['How Often Shower']}</div>}
              </div>
            </div>
          )}

          {/* STEP 2: TRANSPORTATION */}
          {step === 2 && (
            <div className="field-grid">
              <div className="field-full">
                <div className="field-label">
                  Transport <span className="hint">Primary commute mode</span>
                </div>
                <div className="segmented-group">
                  {DATASET_OPTIONS.transports.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`seg-btn ${form.Transport === opt.value ? 'selected' : ''}`}
                      onClick={() => updateField('Transport', opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                {errors.Transport && <div className="field-error">{errors.Transport}</div>}
              </div>

              <div className="field-full">
                <div className="field-label">
                  <label htmlFor="vehicle-type-select">Vehicle Type</label>
                  <span className="hint">
                    {isPrivate ? 'Required for private vehicles' : 'Automatically "Not Applicable" for non-private transit'}
                  </span>
                </div>
                {isPrivate ? (
                  <select
                    id="vehicle-type-select"
                    className="select-control"
                    value={form['Vehicle Type']}
                    onChange={(e) => updateField('Vehicle Type', e.target.value)}
                  >
                    <option value="">Select vehicle fuel type...</option>
                    {DATASET_OPTIONS.vehicleTypes.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                ) : (
                  <div className="alert-banner info" style={{ marginBottom: 0 }}>
                    <Info size={17} style={{ flexShrink: 0, marginTop: '2px' }} />
                    <span>
                      Vehicle Type is set to <strong>Not Applicable</strong> because your selected transport mode is{' '}
                      <strong>{form.Transport}</strong>—matching the structural missingness rule in the 10,000-row dataset.
                    </span>
                  </div>
                )}
                {errors['Vehicle Type'] && <div className="field-error">{errors['Vehicle Type']}</div>}
              </div>

              <div className="field-full">
                <div className="field-label">
                  <label htmlFor="vehicle-distance-input">Vehicle Monthly Distance Km</label>
                  <span className="hint">Dataset range: 0 – 9,999 km</span>
                </div>
                <div className="slider-row">
                  <input
                    type="range"
                    min={0}
                    max={10000}
                    step={25}
                    className="range-slider"
                    value={Math.min(10000, Number(form['Vehicle Monthly Distance Km']) || 0)}
                    onChange={(e) => updateField('Vehicle Monthly Distance Km', Number(e.target.value))}
                    aria-label="Vehicle Monthly Distance Km slider"
                  />
                  <input
                    id="vehicle-distance-input"
                    type="number"
                    min={0}
                    max={50000}
                    className="input-control tabular"
                    value={form['Vehicle Monthly Distance Km']}
                    onChange={(e) => updateField('Vehicle Monthly Distance Km', e.target.value)}
                  />
                </div>
                {errors['Vehicle Monthly Distance Km'] && (
                  <div className="field-error">{errors['Vehicle Monthly Distance Km']}</div>
                )}
              </div>

              <div className="field-full">
                <div className="field-label">
                  Frequency of Traveling by Air <span className="hint">Major regression driver</span>
                </div>
                <div className="segmented-group">
                  {DATASET_OPTIONS.airTravel.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`seg-btn ${form['Frequency of Traveling by Air'] === opt.value ? 'selected' : ''}`}
                      onClick={() => updateField('Frequency of Traveling by Air', opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                {errors['Frequency of Traveling by Air'] && (
                  <div className="field-error">{errors['Frequency of Traveling by Air']}</div>
                )}
              </div>
            </div>
          )}

          {/* STEP 3: HOUSEHOLD & ENERGY */}
          {step === 3 && (
            <div className="field-grid">
              <div className="field-full">
                <div className="field-label">
                  Heating Energy Source <span className="hint">Primary residential heating fuel</span>
                </div>
                <div className="segmented-group">
                  {DATASET_OPTIONS.heatingSources.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`seg-btn ${form['Heating Energy Source'] === opt.value ? 'selected' : ''}`}
                      onClick={() => updateField('Heating Energy Source', opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                {errors['Heating Energy Source'] && (
                  <div className="field-error">{errors['Heating Energy Source']}</div>
                )}
              </div>

              <div className="field-full">
                <div className="field-label">
                  Energy efficiency <span className="hint">Do you prioritize energy-efficient appliances?</span>
                </div>
                <div className="segmented-group">
                  {DATASET_OPTIONS.energyEfficiency.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`seg-btn ${form['Energy efficiency'] === opt.value ? 'selected' : ''}`}
                      onClick={() => updateField('Energy efficiency', opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                {errors['Energy efficiency'] && <div className="field-error">{errors['Energy efficiency']}</div>}
              </div>

              <div className="field-full">
                <div className="field-label">
                  Cooking_With <span className="hint">Multi-select appliances (or leave empty for none)</span>
                </div>
                <div className="chip-toggle-row">
                  {DATASET_OPTIONS.cookingOptions.map((item) => {
                    const selected = form.Cooking_With.includes(item)
                    return (
                      <button
                        key={item}
                        type="button"
                        aria-pressed={selected}
                        className={`chip-toggle ${selected ? 'selected' : ''}`}
                        onClick={() => toggleMultiItem('Cooking_With', item)}
                      >
                        {selected && <Check size={14} color="#54D6E8" />}
                        {item}
                      </button>
                    )
                  })}
                </div>
              </div>
            </div>
          )}

          {/* STEP 4: CONSUMPTION & WASTE */}
          {step === 4 && (
            <div className="field-grid">
              <div>
                <div className="field-label">
                  <label htmlFor="grocery-input">Monthly Grocery Bill</label>
                  <span className="hint">Dataset range: 50 – 299</span>
                </div>
                <div className="slider-row">
                  <input
                    type="range"
                    min={0}
                    max={500}
                    step={5}
                    className="range-slider"
                    value={Math.min(500, Number(form['Monthly Grocery Bill']) || 0)}
                    onChange={(e) => updateField('Monthly Grocery Bill', Number(e.target.value))}
                    aria-label="Monthly Grocery Bill slider"
                  />
                  <input
                    id="grocery-input"
                    type="number"
                    min={0}
                    max={5000}
                    className="input-control tabular"
                    value={form['Monthly Grocery Bill']}
                    onChange={(e) => updateField('Monthly Grocery Bill', e.target.value)}
                  />
                </div>
                {errors['Monthly Grocery Bill'] && (
                  <div className="field-error">{errors['Monthly Grocery Bill']}</div>
                )}
              </div>

              <div>
                <div className="field-label">
                  <label htmlFor="clothes-input">How Many New Clothes Monthly</label>
                  <span className="hint">Dataset range: 0 – 50</span>
                </div>
                <div className="slider-row">
                  <input
                    type="range"
                    min={0}
                    max={60}
                    step={1}
                    className="range-slider"
                    value={Math.min(60, Number(form['How Many New Clothes Monthly']) || 0)}
                    onChange={(e) => updateField('How Many New Clothes Monthly', Number(e.target.value))}
                    aria-label="How Many New Clothes Monthly slider"
                  />
                  <input
                    id="clothes-input"
                    type="number"
                    min={0}
                    max={200}
                    className="input-control tabular"
                    value={form['How Many New Clothes Monthly']}
                    onChange={(e) => updateField('How Many New Clothes Monthly', e.target.value)}
                  />
                </div>
                {errors['How Many New Clothes Monthly'] && (
                  <div className="field-error">{errors['How Many New Clothes Monthly']}</div>
                )}
              </div>

              <div>
                <div className="field-label">
                  Waste Bag Size <span className="hint">Typical weekly bag size</span>
                </div>
                <div className="segmented-group">
                  {DATASET_OPTIONS.wasteBagSizes.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`seg-btn ${form['Waste Bag Size'] === opt.value ? 'selected' : ''}`}
                      onClick={() => updateField('Waste Bag Size', opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                {errors['Waste Bag Size'] && <div className="field-error">{errors['Waste Bag Size']}</div>}
              </div>

              <div>
                <div className="field-label">
                  <label htmlFor="waste-count-input">Waste Bag Weekly Count</label>
                  <span className="hint">Dataset range: 1 – 7 bags/wk</span>
                </div>
                <input
                  id="waste-count-input"
                  type="number"
                  min={0}
                  max={100}
                  className="input-control tabular"
                  value={form['Waste Bag Weekly Count']}
                  onChange={(e) => updateField('Waste Bag Weekly Count', e.target.value)}
                />
                {errors['Waste Bag Weekly Count'] && (
                  <div className="field-error">{errors['Waste Bag Weekly Count']}</div>
                )}
              </div>

              <div className="field-full">
                <div className="field-label">
                  Recycling <span className="hint">Select all materials you regularly recycle</span>
                </div>
                <div className="chip-toggle-row">
                  {DATASET_OPTIONS.recyclingOptions.map((item) => {
                    const selected = form.Recycling.includes(item)
                    return (
                      <button
                        key={item}
                        type="button"
                        aria-pressed={selected}
                        className={`chip-toggle ${selected ? 'selected' : ''}`}
                        onClick={() => toggleMultiItem('Recycling', item)}
                      >
                        {selected && <Check size={14} color="#54D6E8" />}
                        {item}
                      </button>
                    )
                  })}
                </div>
              </div>
            </div>
          )}

          {/* STEP 5: DIGITAL & SOCIAL */}
          {step === 5 && (
            <div className="field-grid">
              <div className="field-full">
                <div className="field-label">
                  Social Activity <span className="hint">Participation in social outings &amp; events</span>
                </div>
                <div className="segmented-group">
                  {DATASET_OPTIONS.socialActivities.map((opt) => (
                    <button
                      key={opt.value}
                      type="button"
                      className={`seg-btn ${form['Social Activity'] === opt.value ? 'selected' : ''}`}
                      onClick={() => updateField('Social Activity', opt.value)}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                {errors['Social Activity'] && <div className="field-error">{errors['Social Activity']}</div>}
              </div>

              <div>
                <div className="field-label">
                  <label htmlFor="tv-pc-input">How Long TV PC Daily Hour</label>
                  <span className="hint">0 – 24 hrs/day</span>
                </div>
                <div className="slider-row">
                  <input
                    type="range"
                    min={0}
                    max={24}
                    step={1}
                    className="range-slider"
                    value={Math.min(24, Number(form['How Long TV PC Daily Hour']) || 0)}
                    onChange={(e) => updateField('How Long TV PC Daily Hour', Number(e.target.value))}
                    aria-label="How Long TV PC Daily Hour slider"
                  />
                  <input
                    id="tv-pc-input"
                    type="number"
                    min={0}
                    max={24}
                    className="input-control tabular"
                    value={form['How Long TV PC Daily Hour']}
                    onChange={(e) => updateField('How Long TV PC Daily Hour', e.target.value)}
                  />
                </div>
                {errors['How Long TV PC Daily Hour'] && (
                  <div className="field-error">{errors['How Long TV PC Daily Hour']}</div>
                )}
              </div>

              <div>
                <div className="field-label">
                  <label htmlFor="internet-input">How Long Internet Daily Hour</label>
                  <span className="hint">0 – 24 hrs/day</span>
                </div>
                <div className="slider-row">
                  <input
                    type="range"
                    min={0}
                    max={24}
                    step={1}
                    className="range-slider"
                    value={Math.min(24, Number(form['How Long Internet Daily Hour']) || 0)}
                    onChange={(e) => updateField('How Long Internet Daily Hour', Number(e.target.value))}
                    aria-label="How Long Internet Daily Hour slider"
                  />
                  <input
                    id="internet-input"
                    type="number"
                    min={0}
                    max={24}
                    className="input-control tabular"
                    value={form['How Long Internet Daily Hour']}
                    onChange={(e) => updateField('How Long Internet Daily Hour', e.target.value)}
                  />
                </div>
                {errors['How Long Internet Daily Hour'] && (
                  <div className="field-error">{errors['How Long Internet Daily Hour']}</div>
                )}
              </div>
            </div>
          )}

          <div className="form-actions">
            <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap' }}>
              <button type="button" className="btn btn-ghost" onClick={handleReset} disabled={submitting}>
                <RotateCcw size={16} />
                Reset
              </button>
              {step > 1 && (
                <button type="button" className="btn btn-secondary" onClick={handlePrev} disabled={submitting}>
                  <ArrowLeft size={16} />
                  Previous
                </button>
              )}
            </div>

            <div>
              {step < PREDICTOR_STEPS.length ? (
                <button key="continue-btn" type="button" className="btn btn-primary" onClick={handleNext}>
                  Continue
                  <ArrowRight size={16} />
                </button>
              ) : (
                <button key="predict-submit-btn" type="submit" className="btn btn-primary btn-lg" disabled={submitting}>
                  {submitting ? (
                    <>
                      <Loader2 size={18} className="orbit-spin-slow" />
                      Predicting with ML Model...
                    </>
                  ) : (
                    <>
                      <Sparkles size={18} />
                      Predict Carbon Footprint
                    </>
                  )}
                </button>
              )}
            </div>
          </div>
        </form>
      </div>
    </div>
  )
}
