import { useEffect, useState } from 'react'
import { Link, NavLink } from 'react-router-dom'
import { ArrowRight, Menu, X } from 'lucide-react'
import { fetchHealth } from '../services/api'

export function Navbar() {
  const [menuOpen, setMenuOpen] = useState(false)
  const [apiOnline, setApiOnline] = useState(null)

  useEffect(() => {
    let active = true
    fetchHealth()
      .then((res) => {
        if (active) setApiOnline(Boolean(res?.model_loaded))
      })
      .catch(() => {
        if (active) setApiOnline(false)
      })
    return () => {
      active = false
    }
  }, [])

  const closeMenu = () => setMenuOpen(false)

  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <Link to="/" className="brand" onClick={closeMenu}>
          <svg
            className="brand-mark"
            viewBox="0 0 36 36"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
            aria-hidden="true"
          >
            <rect x="1.5" y="1.5" width="33" height="33" rx="9" fill="#101B24" stroke="#16C784" strokeWidth="1.5" />
            <circle cx="18" cy="18" r="9.5" stroke="#54D6E8" strokeWidth="1.4" strokeDasharray="3 2.5" />
            <path
              d="M12.5 20.5C12.5 15.5 16.5 11.5 22.5 11.5C22.5 17.5 18.5 21.5 13.5 21.5"
              stroke="#B8F36B"
              strokeWidth="2"
              strokeLinecap="round"
            />
            <circle cx="18" cy="18" r="2.2" fill="#16C784" />
          </svg>
          <span>
            Carbon<span className="brand-accent">Wise</span>
          </span>
        </Link>

        <nav className={`nav-links ${menuOpen ? 'mobile-open' : ''}`} aria-label="Primary navigation">
          <NavLink to="/" end className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`} onClick={closeMenu}>
            Home
          </NavLink>
          <NavLink to="/predict" className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`} onClick={closeMenu}>
            Predict
          </NavLink>
          <NavLink to="/analytics" className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`} onClick={closeMenu}>
            Analytics
          </NavLink>
          <NavLink to="/about" className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`} onClick={closeMenu}>
            About
          </NavLink>
        </nav>

        <div className="nav-actions">
          <span className="status-pill" title="Live FastAPI & Joblib pipeline connection status">
            <span className={`status-dot ${apiOnline === true ? 'online' : apiOnline === false ? 'offline' : ''}`} />
            {apiOnline === true ? 'ML Pipeline Ready' : apiOnline === false ? 'API Offline' : 'Checking API'}
          </span>
          <Link to="/predict" className="btn btn-primary btn-sm" onClick={closeMenu}>
            Get Started
            <ArrowRight size={15} />
          </Link>
          <button
            type="button"
            className="mobile-toggle"
            aria-label={menuOpen ? 'Close navigation menu' : 'Open navigation menu'}
            onClick={() => setMenuOpen((prev) => !prev)}
          >
            {menuOpen ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </div>
    </header>
  )
}
