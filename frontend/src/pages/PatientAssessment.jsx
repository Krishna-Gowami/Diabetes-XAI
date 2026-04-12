import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ChevronRight, RotateCcw } from 'lucide-react'
import axios from 'axios'
import './PatientAssessment.css'

// ── Age → BRFSS category 1–13 ────────────────────────────────────────────────
function ageToCategory(age) {
  const a = parseInt(age, 10)
  if (isNaN(a) || a < 18 || a > 99) return null
  if (a < 25) return 1;  if (a < 30) return 2;  if (a < 35) return 3
  if (a < 40) return 4;  if (a < 45) return 5;  if (a < 50) return 6
  if (a < 55) return 7;  if (a < 60) return 8;  if (a < 65) return 9
  if (a < 70) return 10; if (a < 75) return 11; if (a < 80) return 12
  return 13
}

const DEFAULT = {
  patientName: '', patientMRN: '', contactNumber: '', address: '',
  age: '', BMI: '', Sex: '0',
  HighBP: 0, HighChol: 0, CholCheck: 1, Stroke: 0, HeartDiseaseorAttack: 0,
  Smoker: 0, HvyAlcoholConsump: 0, PhysActivity: 1, Fruits: 1, Veggies: 1, DiffWalk: 0,
  GenHlth: '3', MentHlth: '', PhysHlth: '',
  AnyHealthcare: 1, NoDocbcCost: 0,
  Education: '4', Income: '4',
}

function YesNo({ value, onChange }) {
  return (
    <div className="yn-group">
      <button type="button" className={`yn-btn ${value === 0 ? 'yn-no' : 'yn-off'}`}  onClick={() => onChange(0)}>No</button>
      <button type="button" className={`yn-btn ${value === 1 ? 'yn-yes' : 'yn-off'}`} onClick={() => onChange(1)}>Yes</button>
    </div>
  )
}

const SECTIONS = [
  {
    id: 'admin', layout: 'inputs',
    title: 'Administrative & Identity Details',
    fields: [
      { type: 'text', key: 'patientName',   label: 'Patient Name', hint: 'Full Name' },
      { type: 'text', key: 'patientMRN',    label: 'Medical Record Number (MRN)', hint: 'e.g. MRN-12345' },
      { type: 'text', key: 'contactNumber', label: 'Contact Number', hint: 'Phone or Mobile' },
      { type: 'text', key: 'address',       label: 'Residential Address / Zip Code', hint: 'City, Zip Code' },
    ],
  },
  {
    id: 'demographics', layout: 'inputs',
    title: 'I. Demographics & Anthropometrics',
    fields: [
      { type: 'number', key: 'age',  label: 'Age',                  hint: 'Years (18–99)',  min: 18, max: 99 },
      { type: 'number', key: 'BMI',  label: 'Body Mass Index (BMI)', hint: 'kg/m² (12–98)', min: 12, max: 98 },
      { type: 'select', key: 'Sex',  label: 'Biological Sex',
        options: [{ v: '0', t: 'Female' }, { v: '1', t: 'Male' }] },
    ],
  },
  {
    id: 'clinical', layout: 'binary',
    title: 'II. Clinical History',
    fields: [
      { type: 'binary', key: 'HighBP',               label: 'Diagnosed Hypertension (High Blood Pressure)' },
      { type: 'binary', key: 'HighChol',             label: 'Diagnosed Hyperlipidaemia (High Cholesterol)' },
      { type: 'binary', key: 'CholCheck',            label: 'Cholesterol Check in Past 5 Years' },
      { type: 'binary', key: 'Stroke',               label: 'History of Cerebrovascular Accident (Stroke)' },
      { type: 'binary', key: 'HeartDiseaseorAttack', label: 'Coronary Heart Disease or Myocardial Infarction' },
    ],
  },
  {
    id: 'behavioral', layout: 'binary',
    title: 'III. Behavioral Risk Factors',
    fields: [
      { type: 'binary', key: 'Smoker',            label: 'Tobacco Use (≥100 cigarettes lifetime)' },
      { type: 'binary', key: 'HvyAlcoholConsump', label: 'Heavy Alcohol Consumption (>14 drinks/week men; >7 women)' },
      { type: 'binary', key: 'PhysActivity',      label: 'Physical Activity in Past 30 Days (non-occupational)' },
      { type: 'binary', key: 'Fruits',            label: 'Fruit Consumption ≥1 Time per Day' },
      { type: 'binary', key: 'Veggies',           label: 'Vegetable Consumption ≥1 Time per Day' },
      { type: 'binary', key: 'DiffWalk',          label: 'Difficulty Walking or Climbing Stairs' },
    ],
  },
  {
    id: 'health', layout: 'inputs',
    title: 'IV. Self-Reported Health Status',
    fields: [
      { type: 'select', key: 'GenHlth', label: 'General Health (self-rated)',
        options: [
          { v: '1', t: '1 — Excellent' }, { v: '2', t: '2 — Very Good' },
          { v: '3', t: '3 — Good' },      { v: '4', t: '4 — Fair' },
          { v: '5', t: '5 — Poor' },
        ],
      },
      { type: 'number', key: 'MentHlth', label: 'Poor Mental Health Days (past 30 days)', hint: '0–30 days', min: 0, max: 30 },
      { type: 'number', key: 'PhysHlth', label: 'Poor Physical Health Days (past 30 days)', hint: '0–30 days', min: 0, max: 30 },
    ],
  },
  {
    id: 'healthcare', layout: 'binary',
    title: 'V. Healthcare Access',
    fields: [
      { type: 'binary', key: 'AnyHealthcare', label: 'Has Any Health Insurance / Coverage' },
      { type: 'binary', key: 'NoDocbcCost',   label: 'Could Not Afford To See Doctor (past 12 months)' },
    ],
  },
  {
    id: 'sdoh', layout: 'inputs',
    title: 'VI. Social Determinants of Health',
    fields: [
      { type: 'select', key: 'Education', label: 'Highest Educational Attainment',
        options: [
          { v: '1', t: '1 — Never attended school / Kindergarten only' },
          { v: '2', t: '2 — Grades 1–8 (Elementary)' },
          { v: '3', t: '3 — Grades 9–11 (Some high school)' },
          { v: '4', t: '4 — Grade 12 / GED (High school graduate)' },
          { v: '5', t: '5 — College: 1–3 years (Some college or technical)' },
          { v: '6', t: '6 — College: 4+ years (College graduate)' },
        ],
      },
      { type: 'select', key: 'Income', label: 'Annual Household Income',
        options: [
          { v: '1', t: '1 — < $10,000' },          { v: '2', t: '2 — $10,000–$14,999' },
          { v: '3', t: '3 — $15,000–$19,999' },    { v: '4', t: '4 — $20,000–$24,999' },
          { v: '5', t: '5 — $25,000–$34,999' },    { v: '6', t: '6 — $35,000–$49,999' },
          { v: '7', t: '7 — $50,000–$74,999' },    { v: '8', t: '8 — $75,000 or more' },
        ],
      },
    ],
  },
]

export default function PatientAssessment() {
  const [form, setForm] = useState(DEFAULT)
  const [loading, setLoading] = useState(false)
  const [error, setError]     = useState(null)
  const navigate = useNavigate()

  const set = (k, v) => setForm(f => ({ ...f, [k]: v }))

  const handleSubmit = async (e) => {
    e.preventDefault()
    const ageCat = ageToCategory(form.age)
    if (!ageCat) { setError('Please enter a valid age between 18 and 99.'); return }
    if (!form.BMI || isNaN(parseInt(form.BMI))) { setError('Please enter a valid BMI value.'); return }
    setLoading(true); setError(null)
    try {
      const payload = {
        HighBP:               form.HighBP,
        HighChol:             form.HighChol,
        CholCheck:            form.CholCheck,
        BMI:                  parseInt(form.BMI, 10),
        Smoker:               form.Smoker,
        Stroke:               form.Stroke,
        HeartDiseaseorAttack: form.HeartDiseaseorAttack,
        PhysActivity:         form.PhysActivity,
        Fruits:               form.Fruits,
        Veggies:              form.Veggies,
        HvyAlcoholConsump:    form.HvyAlcoholConsump,
        AnyHealthcare:        form.AnyHealthcare,
        NoDocbcCost:          form.NoDocbcCost,
        GenHlth:              parseInt(form.GenHlth, 10),
        MentHlth:             parseInt(form.MentHlth, 10) || 0,
        PhysHlth:             parseInt(form.PhysHlth, 10) || 0,
        DiffWalk:             form.DiffWalk,
        Sex:                  parseInt(form.Sex, 10),
        Age:                  ageCat,
        Education:            parseInt(form.Education, 10),
        Income:               parseInt(form.Income, 10),
      }
      const res = await axios.post('/api/predict', payload)
      navigate('/results', { state: { result: res.data, input: { ...payload, age_raw: form.age, patientName: form.patientName, patientMRN: form.patientMRN, contactNumber: form.contactNumber, address: form.address } } })
    } catch (err) {
      setError(err?.response?.data?.detail || 'Prediction failed. Ensure the API server is running on port 8000.')
    } finally {
      setLoading(false)
    }
  }

  const renderField = (f) => {
    if (f.type === 'binary') {
      return (
        <div key={f.key} className="cf-row cf-row--binary">
          <span className="cf-label">{f.label}</span>
          <YesNo value={form[f.key]} onChange={v => set(f.key, v)} />
        </div>
      )
    }
    if (f.type === 'text') {
      return (
        <div key={f.key} className="cf-row">
          <span className="cf-label">{f.label}</span>
          <input
            className="cf-input"
            type="text" required
            placeholder={f.hint}
            value={form[f.key]}
            onChange={e => set(f.key, e.target.value)}
          />
        </div>
      )
    }
    if (f.type === 'number') {
      return (
        <div key={f.key} className="cf-row">
          <span className="cf-label">{f.label}</span>
          <input
            className="cf-input"
            type="number" min={f.min} max={f.max} required
            placeholder={f.hint}
            value={form[f.key]}
            onChange={e => set(f.key, e.target.value)}
          />
        </div>
      )
    }
    if (f.type === 'select') {
      return (
        <div key={f.key} className="cf-row">
          <span className="cf-label">{f.label}</span>
          <select className="cf-input cf-select" value={form[f.key]} onChange={e => set(f.key, e.target.value)}>
            {f.options.map(o => <option key={o.v} value={o.v}>{o.t}</option>)}
          </select>
        </div>
      )
    }
    return null
  }

  return (
    <div className="assess-wrap fade-in">
      <div className="assess-hdr">
        <div>
          <h1 className="assess-title">Diabetes Risk Screening — Patient Profile</h1>
          <p className="assess-sub">BRFSS epidemiological screener · 21 BRFSS features · XGBoost + SHAP · Age auto-converted to BRFSS category</p>
        </div>
        <div className="assess-hdr-btns">
          <button type="button" className="btn btn-ghost" onClick={() => setForm(DEFAULT)}>
            <RotateCcw size={13} /> Reset
          </button>
          <button type="submit" form="assess-form" className="btn btn-primary" disabled={loading}>
            {loading ? <><div className="spinner" /> Analysing…</> : <>Run Inference <ChevronRight size={14} /></>}
          </button>
        </div>
      </div>

      {error && (
        <div className="err-bar">
          <span>{error}</span>
          <button type="button" onClick={() => setError(null)}>✕</button>
        </div>
      )}

      <form id="assess-form" onSubmit={handleSubmit}>
        <div className="assess-body">
          {SECTIONS.map(sec => (
            <section key={sec.id} className="cf-section">
              <h2 className="cf-section-title">{sec.title}</h2>
              <div className={`cf-fields cf-fields--${sec.layout}`}>
                {sec.fields.map(renderField)}
              </div>
            </section>
          ))}
        </div>

        <div className="assess-footer">
          <span className="assess-note">
            Screening aid only — not a clinical diagnosis. Diagnosis of diabetes requires laboratory investigations (HbA1c, FPG, OGTT).
          </span>
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? <><div className="spinner" /> Analysing…</> : <>Run Inference <ChevronRight size={14} /></>}
          </button>
        </div>
      </form>
    </div>
  )
}
