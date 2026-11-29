import { Link } from 'react-router-dom'

export function Footer() {
  return (
    <footer className="footer">
      <div className="container footer-inner">
        <div>
          <strong style={{ color: 'var(--text-primary)' }}>CarbonWise</strong> — Understand Your Impact. Predict Your Footprint. Build a Greener Future.
        </div>
        <div style={{ display: 'flex', gap: '20px', flexWrap: 'wrap' }}>
          <Link to="/predict">Predictor</Link>
          <Link to="/analytics">Analytics</Link>
          <Link to="/about">About</Link>
        </div>
      </div>
    </footer>
  )
}
