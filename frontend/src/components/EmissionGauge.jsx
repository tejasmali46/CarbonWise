import { AnimatedCounter } from './AnimatedCounter'

export function EmissionGauge({ value, datasetMax = 8377, datasetMean = 2269.15 }) {
  const ratio = Math.max(0.03, Math.min(1, Number(value) / datasetMax))
  const radius = 104
  const circumference = Math.PI * radius // Half-circle arc length
  const dashOffset = circumference * (1 - ratio)

  return (
    <div className="gauge-wrapper">
      <svg viewBox="0 0 260 155" width="260" height="155" role="img" aria-label={`Predicted carbon emission gauge showing ${value}`}>
        <defs>
          <linearGradient id="gaugeArcGrad" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor="#16C784" />
            <stop offset="55%" stopColor="#54D6E8" />
            <stop offset="100%" stopColor="#B8F36B" />
          </linearGradient>
        </defs>

        {/* Background track */}
        <path
          d="M 26 132 A 104 104 0 0 1 234 132"
          fill="none"
          stroke="rgba(244,247,245,0.1)"
          strokeWidth="16"
          strokeLinecap="round"
        />

        {/* Active arc */}
        <path
          d="M 26 132 A 104 104 0 0 1 234 132"
          fill="none"
          stroke="url(#gaugeArcGrad)"
          strokeWidth="16"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          style={{ transition: 'stroke-dashoffset 0.9s cubic-bezier(0.22, 1, 0.36, 1)' }}
        />

        <text x="130" y="96" textAnchor="middle" fill="#9BAAA5" fontSize="11" fontWeight="600" letterSpacing="1.2">
          ESTIMATED CARBONEMISSION
        </text>
        <text x="130" y="130" textAnchor="middle" fill="#F4F7F5" fontSize="34" fontWeight="800" fontFamily="Plus Jakarta Sans, Inter, sans-serif">
          {Math.round(value).toLocaleString('en-US')}
        </text>
      </svg>

      <div style={{ marginTop: '4px' }}>
        <div style={{ fontSize: '1.65rem', fontWeight: 800, fontFamily: 'var(--font-display)', color: 'var(--emerald)' }}>
          <AnimatedCounter value={value} decimals={2} />
        </div>
        <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)', marginTop: '4px', lineHeight: 1.55 }}>
          Dataset reference mean: <strong className="tabular">{datasetMean.toLocaleString('en-US')}</strong> ·{' '}
          <span style={{ whiteSpace: 'nowrap' }}>Scale range: 306 – {datasetMax.toLocaleString('en-US')}</span>
        </div>
      </div>
    </div>
  )
}
