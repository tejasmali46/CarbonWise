export function HeroTelemetryVisual({ modelInfo }) {
  const r2 = modelInfo?.selected_model_metrics?.R2 ?? 0.9344
  const selectedModel = modelInfo?.selected_model || 'Linear Regression'
  const rows = modelInfo?.dataset_shape?.rows ?? 10000

  return (
    <div className="telemetry-panel" aria-label="CarbonWise machine learning telemetry illustration">
      <div className="telemetry-header">
        <span style={{ color: 'var(--cyan)', fontWeight: 600 }}>CARBONWISE MODEL TELEMETRY</span>
        <span className="tabular">REGRESSION PIPELINE · v{modelInfo?.model_version || '1.0.0'}</span>
      </div>

      <div className="telemetry-svg-wrap">
        <svg viewBox="0 0 380 320" width="100%" style={{ maxWidth: '380px' }} role="img" aria-label="Abstract earth meridian and lifestyle carbon signal rings">
          <defs>
            <radialGradient id="earthCore" cx="45%" cy="40%" r="55%">
              <stop offset="0%" stopColor="#16C784" stopOpacity="0.34" />
              <stop offset="60%" stopColor="#54D6E8" stopOpacity="0.14" />
              <stop offset="100%" stopColor="#080F16" stopOpacity="0" />
            </radialGradient>
            <linearGradient id="arcGrad" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stopColor="#16C784" />
              <stop offset="65%" stopColor="#54D6E8" />
              <stop offset="100%" stopColor="#B8F36B" />
            </linearGradient>
          </defs>

          {/* Glow backdrop */}
          <circle cx="190" cy="160" r="118" fill="url(#earthCore)" />

          {/* Outer rotating orbital ring */}
          <g className="orbit-spin-slow">
            <circle cx="190" cy="160" r="126" fill="none" stroke="rgba(84,214,232,0.22)" strokeWidth="1" strokeDasharray="5 6" />
            <circle cx="190" cy="34" r="4.5" fill="#B8F36B" />
            <circle cx="316" cy="160" r="4" fill="#54D6E8" />
            <circle cx="82" cy="224" r="3.5" fill="#16C784" />
          </g>

          {/* Counter-rotating mid ring */}
          <g className="orbit-spin-reverse">
            <circle cx="190" cy="160" r="98" fill="none" stroke="rgba(22,199,132,0.28)" strokeWidth="1.2" strokeDasharray="18 8 4 8" />
          </g>

          {/* Earth meridian wireframe */}
          <circle cx="190" cy="160" r="68" fill="#0B1620" stroke="url(#arcGrad)" strokeWidth="1.8" />
          <ellipse cx="190" cy="160" rx="34" ry="68" fill="none" stroke="rgba(84,214,232,0.28)" strokeWidth="1" />
          <ellipse cx="190" cy="160" rx="68" ry="26" fill="none" stroke="rgba(84,214,232,0.25)" strokeWidth="1" />
          <line x1="122" y1="160" x2="258" y2="160" stroke="rgba(244,247,245,0.16)" strokeWidth="1" />
          <line x1="190" y1="92" x2="190" y2="228" stroke="rgba(244,247,245,0.16)" strokeWidth="1" />

          {/* Stylized sustainable leaf curve inside earth */}
          <path
            d="M164 176 C164 146, 190 128, 218 128 C218 158, 194 178, 168 178"
            fill="rgba(22,199,132,0.18)"
            stroke="#B8F36B"
            strokeWidth="2.2"
            strokeLinecap="round"
          />
          <path d="M165 178 L199 144" stroke="#16C784" strokeWidth="1.6" strokeLinecap="round" />

          {/* Domain callout badges anchored cleanly */}
          <g>
            <rect x="14" y="54" width="100" height="26" rx="6" fill="#101B24" stroke="rgba(84,214,232,0.3)" />
            <text x="64" y="71" textAnchor="middle" fill="#E2ECE9" fontSize="10.5" fontWeight="600">
              Transport · 0.59 r
            </text>
            <line x1="114" y1="67" x2="142" y2="106" stroke="rgba(84,214,232,0.45)" strokeWidth="1" />
          </g>

          <g>
            <rect x="262" y="64" width="106" height="26" rx="6" fill="#101B24" stroke="rgba(22,199,132,0.35)" />
            <text x="315" y="81" textAnchor="middle" fill="#E2ECE9" fontSize="10.5" fontWeight="600">
              Air &amp; Vehicle Fuel
            </text>
            <line x1="262" y1="77" x2="236" y2="112" stroke="rgba(22,199,132,0.45)" strokeWidth="1" />
          </g>

          <g>
            <rect x="14" y="236" width="106" height="26" rx="6" fill="#101B24" stroke="rgba(184,243,107,0.32)" />
            <text x="67" y="253" textAnchor="middle" fill="#E2ECE9" fontSize="10.5" fontWeight="600">
              Energy &amp; Heating
            </text>
            <line x1="120" y1="246" x2="148" y2="210" stroke="rgba(184,243,107,0.45)" strokeWidth="1" />
          </g>

          <g>
            <rect x="256" y="236" width="112" height="26" rx="6" fill="#101B24" stroke="rgba(84,214,232,0.3)" />
            <text x="312" y="253" textAnchor="middle" fill="#E2ECE9" fontSize="10.5" fontWeight="600">
              Diet &amp; Recycling
            </text>
            <line x1="256" y1="246" x2="232" y2="210" stroke="rgba(84,214,232,0.45)" strokeWidth="1" />
          </g>
        </svg>
      </div>

      <div className="telemetry-footer">
        <div>
          <div className="telemetry-stat-label">Selected Model</div>
          <div className="telemetry-stat-value" style={{ color: 'var(--emerald)' }}>
            {selectedModel}
          </div>
        </div>
        <div>
          <div className="telemetry-stat-label">Test R² Score</div>
          <div className="telemetry-stat-value tabular" style={{ color: 'var(--cyan)' }}>
            {Number(r2).toFixed(4)}
          </div>
        </div>
        <div>
          <div className="telemetry-stat-label">Training Corpus</div>
          <div className="telemetry-stat-value tabular">{rows.toLocaleString()} rows</div>
        </div>
      </div>
    </div>
  )
}
