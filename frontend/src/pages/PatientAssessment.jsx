import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { FlaskConical, Scale, HeartPulse, Leaf, ChevronRight, RotateCcw, Loader2 } from 'lucide-react'
import axios from 'axios'
import './PatientAssessment.css'

const DEFAULT_FORM = {
  GlucoseLevel: '',             HbA1c: '',
  FastingGlucose: '',           LipidLevel: '',
  BMI: '',                      Age: '',
  DiabetesPedigreeFunction: '',
  FamilyHistoryDiabetes: false, Hypertension: false,
  HighCholesterol: false,       HeartDiseaseHistory: false,
  DiffWalk: false,
  SmokingStatus: 'never',       FruitsVeggies: false,
  GenHealth: 3,                 Income: 4,
}

const SECTIONS = [
  {
    id: 'lab',
    icon: '🔬',
    label: 'Lab Values',
    color: '#14b8a6',
    bg: 'rgba(20,184,166,0.08)',
    fields: [
      { key: 'GlucoseLevel',   label: 'Glucose Level',   unit: 'mg/dL', min: 44,  max: 500  },
      { key: 'HbA1c',          label: 'HbA1c',           unit: '%',     min: 3.5, max: 14   },
      { key: 'FastingGlucose', label: 'Fasting Glucose',  unit: 'mg/dL', min: 60,  max: 400  },
      { key: 'LipidLevel',     label: 'Lipid Level',      unit: 'mg/dL', min: 50,  max: 600  },
    ],
  },
  {
    id: 'physical',
    icon: '📊',
    label: 'Physical & Demographics',
    color: '#3b82f6',
    bg: 'rgba(59,130,246,0.08)',
    fields: [
      { key: 'BMI',                      label: 'BMI',                      unit: 'kg/m²', min: 10,  max: 70  },
      { key: 'Age',                      label: 'Age',                      unit: 'yrs',   min: 1,   max: 120 },
      { key: 'DiabetesPedigreeFunction', label: 'Diabetes Pedigree Function', unit: '',    min: 0,   max: 2.5 },
    ],
  },
]

const TOGGLES = [
  { key: 'FamilyHistoryDiabetes', label: 'Family History of Diabetes', icon: '🧬' },
  { key: 'Hypertension',          label: 'Hypertension',               icon: '💊' },
  { key: 'HighCholesterol',       label: 'High Cholesterol',           icon: '🩸' },
  { key: 'HeartDiseaseHistory',   label: 'Heart Disease History',      icon: '❤️' },
  { key: 'DiffWalk',              label: 'Difficulty Walking',          icon: '🚶' },
  { key: 'FruitsVeggies',         label: 'Fruits & Vegetables Daily',  icon: '🥦' },
]

export default function PatientAssessment() {
  const [form, setForm]     = useState(DEFAULT_FORM)
  const [loading, setLoading] = useState(false)
  const [error, setError]   = useState(null)
  const navigate = useNavigate()

  const setVal = (key, val) => setForm(f => ({ ...f, [key]: val }))

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    try {
      const payload = {
        ...form,
        GlucoseLevel:             parseFloat(form.GlucoseLevel),
        HbA1c:                    parseFloat(form.HbA1c),
        FastingGlucose:           parseFloat(form.FastingGlucose),
        LipidLevel:               parseFloat(form.LipidLevel),
        BMI:                      parseFloat(form.BMI),
        Age:                      parseInt(form.Age),
        DiabetesPedigreeFunction: parseFloat(form.DiabetesPedigreeFunction),
        FamilyHistoryDiabetes:    form.FamilyHistoryDiabetes ? 1 : 0,
        Hypertension:             form.Hypertension ? 1 : 0,
        HighCholesterol:          form.HighCholesterol ? 1 : 0,
        HeartDiseaseHistory:      form.HeartDiseaseHistory ? 1 : 0,
        DiffWalk:                 form.DiffWalk ? 1 : 0,
        FruitsVeggies:            form.FruitsVeggies ? 1 : 0,
        GenHealth:                parseInt(form.GenHealth),
        Income:                   parseInt(form.Income),
      }
      const res = await axios.post('/api/predict', payload)
      navigate('/results', { state: { result: res.data, input: payload } })
    } catch (err) {
      setError(err?.response?.data?.detail || 'Prediction failed. Is the API running?')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="assessment fade-in">
      {/* Header */}
      <div className="assessment-header">
        <div>
          <h1 className="page-title">Patient Risk Assessment</h1>
          <p className="page-sub">Complete the clinical profile below for AI-powered diabetes risk prediction with SHAP explainability</p>
        </div>
        <button type="submit" form="assessment-form" className="btn btn-primary" disabled={loading}>
          {loading ? <><div className="spinner" /> Running…</> : <>Run Assessment <ChevronRight size={16} /></>}
        </button>
      </div>

      {error && (
        <div className="error-banner">
          <span>⚠️ {error}</span>
          <button onClick={() => setError(null)}>✕</button>
        </div>
      )}

      <form id="assessment-form" onSubmit={handleSubmit}>
        {/* Numeric sections */}
        {SECTIONS.map(sec => (
          <div key={sec.id} className="card form-section" style={{ marginBottom: 20 }}>
            <div className="section-header">
              <div className="section-icon" style={{ background: sec.bg }}>
                <span style={{ fontSize: 18 }}>{sec.icon}</span>
              </div>
              <h2 className="section-title" style={{ color: sec.color }}>{sec.label}</h2>
            </div>
            <div className="fields-grid">
              {sec.fields.map(field => (
                <div key={field.key} className="field-group">
                  <label className="field-label">{field.label}</label>
                  <div className="input-wrapper">
                    <input
                      className="input"
                      type="number"
                      step="any"
                      min={field.min}
                      max={field.max}
                      required
                      placeholder={`${field.min} – ${field.max}`}
                      value={form[field.key]}
                      onChange={e => setVal(field.key, e.target.value)}
                    />
                    {field.unit && <span className="input-unit">{field.unit}</span>}
                  </div>
                </div>
              ))}
            </div>
          </div>
        ))}

        {/* Medical History toggles */}
        <div className="card form-section" style={{ marginBottom: 20 }}>
          <div className="section-header">
            <div className="section-icon" style={{ background: 'rgba(139,92,246,0.08)' }}>
              <span style={{ fontSize: 18 }}>🏥</span>
            </div>
            <h2 className="section-title" style={{ color: '#8b5cf6' }}>Medical History & Lifestyle</h2>
          </div>
          <div className="toggles-grid">
            {TOGGLES.map(t => (
              <div key={t.key} className="toggle-wrapper">
                <div className="toggle-label-wrap">
                  <span className="toggle-emoji">{t.icon}</span>
                  <span className="toggle-text">{t.label}</span>
                </div>
                <label className="toggle">
                  <input
                    type="checkbox"
                    checked={form[t.key]}
                    onChange={e => setVal(t.key, e.target.checked)}
                  />
                  <span className="toggle-slider" />
                </label>
              </div>
            ))}
          </div>
        </div>

        {/* Lifestyle dropdowns */}
        <div className="card form-section" style={{ marginBottom: 24 }}>
          <div className="section-header">
            <div className="section-icon" style={{ background: 'rgba(34,197,94,0.08)' }}>
              <span style={{ fontSize: 18 }}>🌿</span>
            </div>
            <h2 className="section-title" style={{ color: '#22c55e' }}>Lifestyle Indicators</h2>
          </div>
          <div className="fields-grid">
            <div className="field-group">
              <label className="field-label">Smoking Status</label>
              <select className="input" value={form.SmokingStatus} onChange={e => setVal('SmokingStatus', e.target.value)}>
                <option value="never">Never</option>
                <option value="former">Former Smoker</option>
                <option value="current">Current Smoker</option>
              </select>
            </div>
            <div className="field-group">
              <label className="field-label">General Health</label>
              <select className="input" value={form.GenHealth} onChange={e => setVal('GenHealth', e.target.value)}>
                <option value={1}>1 — Excellent</option>
                <option value={2}>2 — Very Good</option>
                <option value={3}>3 — Good</option>
                <option value={4}>4 — Fair</option>
                <option value={5}>5 — Poor</option>
              </select>
            </div>
            <div className="field-group">
              <label className="field-label">Income Level</label>
              <select className="input" value={form.Income} onChange={e => setVal('Income', e.target.value)}>
                {[1,2,3,4,5,6,7,8].map(n => (
                  <option key={n} value={n}>Level {n}</option>
                ))}
              </select>
            </div>
          </div>
        </div>

        {/* Bottom actions */}
        <div className="form-actions">
          <button type="button" className="btn btn-ghost" onClick={() => setForm(DEFAULT_FORM)}>
            <RotateCcw size={15} /> Reset Form
          </button>
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading
              ? <><div className="spinner" /> Analysing…</>
              : <>Predict Risk <ChevronRight size={16} /></>
            }
          </button>
        </div>
      </form>
    </div>
  )
}
