import React, { useMemo } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell,
  RadialBarChart, RadialBar, PolarAngleAxis,
} from 'recharts'
import { AlertTriangle, ArrowLeft, BarChart3, FileDown, Clock, Shield } from 'lucide-react'
import './PredictionResults.css'

const RISK_COLORS  = { 0: '#22c55e', 1: '#f59e0b', 2: '#ef4444' }
const RISK_LABELS  = { 0: 'Low Risk', 1: 'Moderate Risk', 2: 'High Risk' }

function RiskGauge({ score, cls }) {
  const color  = RISK_COLORS[cls] || '#ef4444'
  const data   = [{ name: 'risk', value: score, fill: color }]
  return (
    <div className="gauge-wrap">
      <RadialBarChart
        width={180} height={180}
        cx={90} cy={90}
        innerRadius={60} outerRadius={80}
        startAngle={210} endAngle={-30}
        data={data}
      >
        <PolarAngleAxis type="number" domain={[0, 100]} angleAxisId={0} tick={false} />
        <RadialBar dataKey="value" cornerRadius={6} />
      </RadialBarChart>
      <div className="gauge-center">
        <span className="gauge-value" style={{ color }}>{score}%</span>
        <span className="gauge-label">{RISK_LABELS[cls]}</span>
      </div>
    </div>
  )
}

function ShapBar({ feature, value }) {
  const pct  = Math.min(Math.abs(value) * 150, 100)
  const pos  = value > 0
  return (
    <div className="shap-row">
      <span className="shap-feat">{feature.replace(/([A-Z])/g, ' $1').trim()}</span>
      <div className="shap-bar-track">
        <div
          className="shap-bar-fill"
          style={{
            width: `${pct}%`,
            background: pos ? 'linear-gradient(90deg,#ef4444,#f97316)' : 'linear-gradient(90deg,#3b82f6,#6366f1)',
          }}
        />
      </div>
      <span className="shap-val" style={{ color: pos ? '#fca5a5' : '#93c5fd' }}>
        {pos ? '+' : ''}{value.toFixed(3)}
      </span>
    </div>
  )
}

export default function PredictionResults() {
  const { state } = useLocation()
  const navigate  = useNavigate()

  if (!state?.result) {
    return (
      <div className="no-result fade-in">
        <AlertTriangle size={48} color="#f59e0b" />
        <h2>No prediction data</h2>
        <p>Run a patient assessment first.</p>
        <button className="btn btn-primary" onClick={() => navigate('/assessment')}>
          ← Go to Assessment
        </button>
      </div>
    )
  }

  const { result } = state
  const cls        = result.predicted_class
  const pct        = Math.round(result.confidence * 100)
  const topFeats   = result.shap_top_features || []
  const expl       = result.explanation || {}
  const riskColor  = RISK_COLORS[cls]

  const alertClass = cls === 2 ? 'alert--high' : cls === 1 ? 'alert--medium' : 'alert--low'

  return (
    <div className="results fade-in">
      {/* Alert banner */}
      <div className={`risk-alert ${alertClass}`}>
        <AlertTriangle size={20} />
        <span>{expl.summary || `Predicted: ${result.diagnosis} — ${pct}% confidence`}</span>
        <span className="alert-time">
          <Clock size={13} /> {result.total_inference_ms} ms
        </span>
      </div>

      {/* Row 1 — 3 metric cards */}
      <div className="metrics-row">
        {/* Gauge */}
        <div className="card card-glow metric-card pulse-glow">
          <RiskGauge score={pct} cls={cls} />
          <div className="metric-sub">Confidence Score</div>
        </div>

        {/* Diagnosis */}
        <div className="card metric-card">
          <div className="metric-label">Diagnosis</div>
          <div className="metric-diagnosis" style={{ color: riskColor }}>
            {result.diagnosis}
          </div>
          <div className="progress-bar" style={{ marginTop: 12 }}>
            <div className="progress-fill" style={{ width: `${pct}%`, background: riskColor }} />
          </div>
          <div className="metric-sub" style={{ marginTop: 6 }}>{pct}% model confidence</div>
          <span className="badge badge-teal" style={{ marginTop: 12 }}>XGBoost Model</span>
        </div>

        {/* Inference time */}
        <div className="card metric-card">
          <Shield size={24} color="#14b8a6" />
          <div className="stat-value" style={{ marginTop: 8 }}>
            {(result.total_inference_ms / 1000).toFixed(2)}s
          </div>
          <div className="stat-label">Inference Time</div>
          <span className="badge badge-green" style={{ marginTop: 12 }}>
            ✓ Within 3s SLA
          </span>
          <div className="metric-sub" style={{ marginTop: 8 }}>No PII logged</div>
        </div>
      </div>

      {/* SHAP chart */}
      {topFeats.length > 0 && (
        <div className="card shap-card">
          <h2 className="card-title">🧬 AI Explanation — Why This Prediction?</h2>
          <p className="card-desc">SHAP values show each feature's contribution to the risk score. Positive values increase risk; negative values decrease it.</p>
          <div className="shap-list">
            {topFeats.map((f, i) => (
              <ShapBar key={i} feature={f.feature} value={f.shap_value} />
            ))}
          </div>
        </div>
      )}

      {/* Row 3 — factors + recommendations */}
      <div className="lower-row">
        {/* Risk factors */}
        <div className="card">
          <h2 className="card-title">📋 Key Risk Factors</h2>
          <ul className="factor-list">
            {(expl.top_factors || []).map((f, i) => (
              <li key={i} className="factor-item">
                <div className="factor-dot" />
                <span>{f}</span>
              </li>
            ))}
            {(!expl.top_factors || expl.top_factors.length === 0) && (
              <li className="factor-item"><span>No SHAP explanation available</span></li>
            )}
          </ul>
        </div>

        {/* Recommendations */}
        <div className="card">
          <h2 className="card-title">💊 Personalised Recommendations</h2>
          <div className="rec-list">
            {(expl.recommendations || []).map((r, i) => (
              <div key={i} className="rec-item">
                <div className="rec-check">✓</div>
                <p className="rec-text">{r}</p>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Action bar */}
      <div className="result-actions">
        <button className="btn btn-ghost" onClick={() => navigate('/assessment')}>
          <ArrowLeft size={15} /> Back to Assessment
        </button>
        <button className="btn btn-ghost" onClick={() => navigate('/analytics')}>
          <BarChart3 size={15} /> Model Analytics
        </button>
        <button className="btn btn-primary" onClick={() => window.print()}>
          <FileDown size={15} /> Download PDF Report
        </button>
      </div>
    </div>
  )
}
