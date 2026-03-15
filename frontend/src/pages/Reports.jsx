import React from 'react'
import { FileText, Download, Eye } from 'lucide-react'

const MOCK_REPORTS = [
  { id: 1, patient: 'Anonymous Patient #1', date: '2026-03-15', risk: 'High',     class: 2, confidence: 87 },
  { id: 2, patient: 'Anonymous Patient #2', date: '2026-03-14', risk: 'Moderate', class: 1, confidence: 62 },
  { id: 3, patient: 'Anonymous Patient #3', date: '2026-03-13', risk: 'Low',      class: 0, confidence: 91 },
]

const RISK_BADGE = { 0: 'badge-green', 1: 'badge-amber', 2: 'badge-red' }

export default function Reports() {
  return (
    <div style={{ maxWidth: 800 }} className="fade-in">
      <div style={{ marginBottom: 28 }}>
        <h1 className="page-title">Patient Reports</h1>
        <p className="page-sub">Download and review AI-generated risk reports. No PII is stored — reports are session-only.</p>
      </div>

      <div className="card" style={{ marginBottom: 20 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, marginBottom: 20 }}>
          <FileText size={20} color="#14b8a6" />
          <h2 style={{ fontSize: 16, fontWeight: 700 }}>Session Reports</h2>
          <span className="badge badge-teal" style={{ marginLeft: 'auto' }}>Session Only · No PII</span>
        </div>

        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: 13 }}>
          <thead>
            <tr>
              {['Patient ID', 'Date', 'Risk Level', 'Confidence', 'Actions'].map(h => (
                <th key={h} style={{
                  textAlign: 'left', padding: '10px 12px',
                  background: 'var(--bg-elevated)', color: 'var(--text-muted)',
                  fontSize: 11, textTransform: 'uppercase', letterSpacing: '0.06em',
                  borderBottom: '1px solid var(--border-subtle)',
                }}>
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {MOCK_REPORTS.map(r => (
              <tr key={r.id}>
                <td style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}>
                  {r.patient}
                </td>
                <td style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-muted)' }}>
                  {r.date}
                </td>
                <td style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)' }}>
                  <span className={`badge ${RISK_BADGE[r.class]}`}>{r.risk}</span>
                </td>
                <td style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)', color: 'var(--text-secondary)' }}>
                  {r.confidence}%
                </td>
                <td style={{ padding: '10px 12px', borderBottom: '1px solid var(--border-subtle)' }}>
                  <div style={{ display: 'flex', gap: 8 }}>
                    <button className="btn btn-ghost" style={{ padding: '6px 12px', fontSize: 12 }}>
                      <Eye size={13} /> View
                    </button>
                    <button className="btn btn-primary" style={{ padding: '6px 12px', fontSize: 12 }} onClick={() => window.print()}>
                      <Download size={13} /> PDF
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card" style={{ background: 'rgba(239,68,68,0.05)', borderColor: 'rgba(239,68,68,0.2)' }}>
        <div style={{ display: 'flex', gap: 12, alignItems: 'flex-start' }}>
          <span style={{ fontSize: 20 }}>🔒</span>
          <div>
            <p style={{ fontWeight: 600, color: '#fca5a5' }}>Privacy Notice</p>
            <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginTop: 4 }}>
              Patient data is <strong>not persisted beyond the current session</strong>. No PII is logged.
              All predictions are processed in-memory and cleared on session end (FR-18, NFR Security).
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}
