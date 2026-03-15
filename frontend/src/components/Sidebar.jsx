import React from 'react'
import { NavLink } from 'react-router-dom'
import { Activity, Stethoscope, BarChart3, FileText, Settings, Wifi } from 'lucide-react'
import './Sidebar.css'

const NAV_ITEMS = [
  { to: '/assessment', icon: Stethoscope, label: 'Patient Assessment' },
  { to: '/results',    icon: Activity,    label: 'Prediction Results' },
  { to: '/analytics',  icon: BarChart3,   label: 'Model Analytics'   },
  { to: '/reports',    icon: FileText,    label: 'Reports'            },
]

export default function Sidebar() {
  return (
    <aside className="sidebar">
      {/* Logo */}
      <div className="sidebar-logo">
        <div className="logo-icon">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
            <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2z" fill="#14b8a6" opacity="0.2"/>
            <path d="M12 6v6l4 2" stroke="#14b8a6" strokeWidth="2" strokeLinecap="round"/>
            <circle cx="12" cy="12" r="2" fill="#14b8a6"/>
            <path d="M7 10c.5-2 2-3.5 5-3.5" stroke="#5eead4" strokeWidth="1.5" strokeLinecap="round"/>
          </svg>
        </div>
        <div>
          <div className="logo-title">DiabetesXAI</div>
          <div className="logo-sub">AI Medical Analytics</div>
        </div>
      </div>

      {/* Navigation */}
      <nav className="sidebar-nav">
        {NAV_ITEMS.map(({ to, icon: Icon, label }) => (
          <NavLink key={to} to={to} className={({ isActive }) =>
            `nav-item ${isActive ? 'nav-item--active' : ''}`
          }>
            <Icon size={18} />
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>

      {/* Status */}
      <div className="sidebar-footer">
        <div className="api-status">
          <div className="status-dot status-dot--online" />
          <div>
            <div className="status-label">API Status</div>
            <div className="status-value">Connected</div>
          </div>
        </div>
        <div className="version-tag">v2.0.0 · XGBoost</div>
      </div>
    </aside>
  )
}
