import React from 'react'
import { Routes, Route, Navigate } from 'react-router-dom'
import Sidebar from './components/Sidebar'
import PatientAssessment from './pages/PatientAssessment'
import PredictionResults from './pages/PredictionResults'
import ModelAnalytics from './pages/ModelAnalytics'
import Reports from './pages/Reports'

export default function App() {
  return (
    <div style={{ display: 'flex', minHeight: '100vh', width: '100%' }}>
      <Sidebar />
      <main style={{
        flex: 1,
        overflowY: 'auto',
        background: 'var(--bg-surface)',
        padding: '32px',
        minHeight: '100vh',
      }}>
        <Routes>
          <Route path="/"              element={<Navigate to="/assessment" replace />} />
          <Route path="/assessment"    element={<PatientAssessment />} />
          <Route path="/results"       element={<PredictionResults />} />
          <Route path="/analytics"     element={<ModelAnalytics />} />
          <Route path="/reports"       element={<Reports />} />
        </Routes>
      </main>
    </div>
  )
}
