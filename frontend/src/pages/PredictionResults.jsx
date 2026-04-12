import React, { useMemo } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  Cell, ReferenceLine, CartesianGrid, LabelList,
} from 'recharts'
import { ArrowLeft, BarChart3, FileDown, AlertTriangle } from 'lucide-react'
import './PredictionResults.css'

const DIAG_COLORS = { 0: '#22c55e', 1: '#f59e0b', 2: '#ef4444' }
const DIAG_LABELS = { 0: 'Non-Diabetic', 1: 'Pre-diabetic / At Risk', 2: 'Diabetic' }
const DIAG_ICD    = { 0: 'Z83.3', 1: 'R73.09', 2: 'E11.9' }

const FEAT_NAMES = {
  HighBP: 'Hypertension', HighChol: 'Hyperlipidaemia',
  CholCheck: 'Cholesterol Check', BMI: 'Body Mass Index',
  Smoker: 'Tobacco Use', Stroke: 'Stroke History',
  HeartDiseaseorAttack: 'Heart Disease/Attack', PhysActivity: 'Physical Activity',
  Fruits: 'Fruit Consumption', Veggies: 'Vegetable Consumption',
  HvyAlcoholConsump: 'Heavy Alcohol Use', AnyHealthcare: 'Healthcare Coverage',
  NoDocbcCost: 'No Doctor (Cost)', GenHlth: 'General Health (self-rated)',
  MentHlth: 'Mental Health Days', PhysHlth: 'Physical Health Days',
  DiffWalk: 'Difficulty Walking', Sex: 'Biological Sex',
  Age: 'Age Category (BRFSS)', Education: 'Education Level',
  Income: 'Income Level',
}

// ── Probability strip ─────────────────────────────────────────────────────────
function ProbStrip({ probabilities }) {
  const entries = Object.entries(probabilities).sort((a, b) => +a[0] - +b[0])
  const colors  = ['#22c55e', '#f59e0b', '#ef4444']
  const labels  = ['Non-Diabetic', 'Pre-diabetic', 'Diabetic']
  return (
    <div className="prob-wrap">
      <div className="prob-strip">
        {entries.map(([k, v], i) => (
          <div key={k} className="prob-seg" style={{ width: `${v * 100}%`, background: colors[i] }} />
        ))}
      </div>
      <div className="prob-legend">
        {entries.map(([k, v], i) => (
          <div key={k} className="prob-leg-item">
            <div className="prob-leg-dot" style={{ background: colors[i] }} />
            <span>{labels[i]}</span>
            <strong>{(v * 100).toFixed(1)}%</strong>
          </div>
        ))}
      </div>
    </div>
  )
}

// ── Custom label for SHAP bars ────────────────────────────────────────────────
function ShapLabel(props) {
  const { x, y, width, height, value } = props
  if (value === undefined || value === null) return null
  const isPos = value >= 0
  const lx = isPos ? x + width + 5 : x - 5
  const anchor = isPos ? 'start' : 'end'
  return (
    <text
      x={lx} y={y + height / 2}
      textAnchor={anchor} dominantBaseline="middle"
      style={{ fontSize: 11, fill: '#64748b', fontFamily: 'monospace' }}
    >
      {value > 0 ? `+${value.toFixed(3)}` : value.toFixed(3)}
    </text>
  )
}

// ── SHAP Waterfall chart ──────────────────────────────────────────────────────
function ShapWaterfall({ features }) {
  const data = useMemo(() =>
    [...features]
      .sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value))
      .map(f => ({
        feature: FEAT_NAMES[f.feature] || f.feature,
        value:   parseFloat(f.shap_value.toFixed(4)),
      })),
    [features]
  )

  const maxAbs = Math.max(...data.map(d => Math.abs(d.value)), 0.01)
  const domain = [-maxAbs * 1.35, maxAbs * 1.35]
  const chartH = Math.max(data.length * 32 + 60, 160)

  return (
    <div className="shap-waterfall">
      <ResponsiveContainer width="100%" height={chartH}>
        <BarChart layout="vertical" data={data} margin={{ top: 8, right: 80, left: 8, bottom: 8 }}>
          <CartesianGrid horizontal={false} strokeDasharray="3 3" stroke="rgba(148,163,184,0.08)" />
          <XAxis
            type="number" domain={domain}
            tickFormatter={v => v.toFixed(2)}
            tick={{ fontSize: 10, fill: '#475569' }}
            axisLine={{ stroke: '#334155' }} tickLine={false}
          />
          <YAxis
            type="category" dataKey="feature" width={170}
            tick={{ fontSize: 12, fill: '#94a3b8' }}
            axisLine={false} tickLine={false}
          />
          <ReferenceLine x={0} stroke="#475569" strokeWidth={1.5} strokeDasharray="4 2" />
          <Tooltip
            contentStyle={{ background: '#1e2d3d', border: '1px solid #334155', borderRadius: 6, fontSize: 12 }}
            formatter={(v) => [v > 0 ? `+${v}` : `${v}`, 'SHAP Value (log-odds)']}
            labelStyle={{ color: '#f1f5f9', fontWeight: 600 }}
            cursor={{ fill: 'rgba(255,255,255,0.03)' }}
          />
          <Bar dataKey="value" barSize={18} isAnimationActive={false}>
            {data.map((entry, i) => (
              <Cell key={i} fill={entry.value >= 0 ? '#ef4444' : '#3b82f6'} fillOpacity={0.85} />
            ))}
            <LabelList dataKey="value" content={<ShapLabel />} />
          </Bar>
        </BarChart>
      </ResponsiveContainer>

      <div className="shap-legend">
        <div className="shap-leg-item">
          <div className="shap-leg-dot" style={{ background: '#ef4444' }} />
          <span>Increases diabetes risk (positive log-odds contribution)</span>
        </div>
        <div className="shap-leg-item">
          <div className="shap-leg-dot" style={{ background: '#3b82f6' }} />
          <span>Decreases diabetes risk (negative log-odds contribution)</span>
        </div>
        <div className="shap-leg-item">
          <div style={{ width: 20, height: 2, background: '#475569', borderRadius: 1 }} />
          <span>Baseline E[f(x)] — population mean prediction</span>
        </div>
      </div>
    </div>
  )
}

// ── Main component ────────────────────────────────────────────────────────────
export default function PredictionResults() {
  const { state } = useLocation()
  const navigate  = useNavigate()

  if (!state?.result) {
    return (
      <div className="no-result fade-in">
        <AlertTriangle size={40} color="#f59e0b" />
        <h2>No inference result</h2>
        <p>Run a patient assessment first.</p>
        <button className="btn btn-primary" onClick={() => navigate('/assessment')}>
          Go to Assessment
        </button>
      </div>
    )
  }

  const { result } = state
  const cls      = result.predicted_class
  const pct      = (result.confidence * 100).toFixed(1)
  const topFeats = result.shap_top_features || []
  const expl     = result.explanation || {}
  const probs    = result.probabilities || {}
  const color    = DIAG_COLORS[cls] ?? '#ef4444'
  const input    = state.input || {}

  return (
    <div className="results fade-in">

      {/* ── Print Header (Report only) ── */}
      <div className="print-header">
        <div className="ph-left">
          <div className="ph-clinic">DiabetesXAI Clinical Analytics</div>
          <div className="ph-doc-title">CONFIDENTIAL PATIENT REPORT</div>
        </div>
        <div className="ph-right">
          <div>Report Date: {new Date().toLocaleDateString('en-GB')}</div>
          <div>Report ID: REP-{Math.random().toString(36).substr(2, 8).toUpperCase()}</div>
        </div>
      </div>
      
      <div className="print-patient-card">
        <div className="ppc-row">
          <span className="ppc-label">Patient Name:</span>
          <span className="ppc-val">{input.patientName || 'N/A'}</span>
          <span className="ppc-label">Medical Record Number (MRN):</span>
          <span className="ppc-val">{input.patientMRN || 'N/A'}</span>
        </div>
        <div className="ppc-row">
          <span className="ppc-label">Contact Number:</span>
          <span className="ppc-val">{input.contactNumber || 'N/A'}</span>
          <span className="ppc-label">Residential Address / Zip:</span>
          <span className="ppc-val">{input.address || 'N/A'}</span>
        </div>
      </div>

      {/* ── Page header ── */}
      <div className="res-hdr">
        <div>
          <h1 className="res-title">Inference Report</h1>
          <p className="res-sub">
            BRFSS-based XAI Diabetes Risk Assessment &nbsp;·&nbsp; {result.total_inference_ms} ms total latency
          </p>
        </div>
        <div style={{ display: 'flex', gap: 8 }}>
          <button className="btn btn-ghost" onClick={() => navigate('/assessment')}>
            <ArrowLeft size={13} /> New Assessment
          </button>
          <button className="btn btn-primary" onClick={() => window.print()}>
            <FileDown size={13} /> Export PDF
          </button>
        </div>
      </div>

      {/* ── Summary strip ── */}
      <div className="res-summary">
        <div className="res-diag-block">
          <span className="res-stat-label">Predicted Classification</span>
          <span className="res-diag-val" style={{ color }}>{DIAG_LABELS[cls]}</span>
          <span className="res-diag-icd">ICD-10 reference: {DIAG_ICD[cls]}</span>
        </div>
        <div className="res-stat">
          <span className="res-stat-label">Model Confidence</span>
          <span className="res-stat-val">{pct}%</span>
          <div className="res-conf-bar">
            <div className="res-conf-fill" style={{ width: `${pct}%`, background: color }} />
          </div>
        </div>
        <div className="res-stat">
          <span className="res-stat-label">Inference Latency</span>
          <span className="res-stat-val">{parseFloat(result.total_inference_ms).toFixed(0)} ms</span>
        </div>
        <div className="res-stat">
          <span className="res-stat-label">SHAP Features</span>
          <span className="res-stat-val">{topFeats.length}</span>
        </div>
      </div>

      {/* ── Class probability distribution ── */}
      {Object.keys(probs).length > 0 && (
        <div className="res-card">
          <h2 className="res-card-title">Class Probability Distribution</h2>
          <p className="res-card-desc">
            Posterior probability P(class | patient features) across all outcome classes. Values sum to 1.00.
          </p>
          <ProbStrip probabilities={probs} />
        </div>
      )}

      {/* ── SHAP Waterfall — centrepiece ── */}
      <div className="res-card shap-star">
        <h2 className="res-card-title">SHAP Feature Attribution — Waterfall Analysis</h2>
        <p className="res-card-desc">
          Each bar shows the marginal contribution of one feature to shifting the prediction from the
          population baseline E[f(x)]. Values are in log-odds units. Features sorted by |SHAP| magnitude.
          Red bars push toward Diabetic; blue bars push away from Diabetic.
        </p>
        {topFeats.length > 0
          ? <ShapWaterfall features={topFeats} />
          : <p className="res-empty">No SHAP attribution data returned by the model pipeline.</p>
        }
      </div>

      {/* ── Risk factors + recommendations ── */}
      <div className="res-lower">
        <div className="res-card">
          <h2 className="res-card-title">Identified Risk Factors</h2>
          <ul className="rf-list">
            {(expl.top_factors || []).map((f, i) => (
              <li key={i} className="rf-item">
                <span className="rf-idx">{String(i + 1).padStart(2, '0')}</span>
                <span>{f}</span>
              </li>
            ))}
            {(!expl.top_factors || expl.top_factors.length === 0) && (
              <li className="rf-item"><span>No risk factor data available.</span></li>
            )}
          </ul>
        </div>
        <div className="res-card">
          <h2 className="res-card-title">Clinical Recommendations</h2>
          <ol className="rec-list">
            {(expl.recommendations || []).map((r, i) => (
              <li key={i} className="rec-item">{r}</li>
            ))}
            {(!expl.recommendations || expl.recommendations.length === 0) && (
              <li className="rec-item">No recommendations available from the model pipeline.</li>
            )}
          </ol>
        </div>
      </div>

      {/* ── Action bar ── */}
      <div className="res-actions">
        <button className="btn btn-ghost" onClick={() => navigate('/assessment')}>
          <ArrowLeft size={13} /> Back to Assessment
        </button>
        <button className="btn btn-ghost" onClick={() => navigate('/analytics')}>
          <BarChart3 size={13} /> Model Analytics
        </button>
        <button className="btn btn-primary" onClick={() => window.print()}>
          <FileDown size={13} /> Export PDF
        </button>
      </div>
    </div>
  )
}
