const PLACEHOLDER_STATS = [
  { value: '—', label: 'Shot Attempts' },
  { value: '—', label: 'Field Goal %' },
  { value: '—', label: 'Players Tracked' },
  { value: '—', label: 'Frames Analysed' },
]

export default function Dashboard() {
  return (
    <div className="page">
      <div className="page-header">
        <h1>Dashboard</h1>
        <p>View aggregated statistics and insights from your analysed videos and live sessions.</p>
      </div>

      <div className="stats-grid">
        {PLACEHOLDER_STATS.map(({ value, label }) => (
          <div className="stat-card" key={label}>
            <div className="stat-value">{value}</div>
            <div className="stat-label">{label}</div>
          </div>
        ))}
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '2fr 1fr', gap: '1rem' }}>
        <div className="card">
          <h2>Shot Chart</h2>
          <div
            className="placeholder-zone"
            style={{ minHeight: '200px', display: 'flex', alignItems: 'center', justifyContent: 'center', flexDirection: 'column' }}
          >
            <span className="icon">🏀</span>
            <p>Court heatmap will render here after analysis</p>
          </div>
        </div>

        <div className="card">
          <h2>Recent Sessions</h2>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem', marginTop: '0.5rem' }}>
            {['No sessions yet'].map((s) => (
              <div
                key={s}
                style={{
                  padding: '0.6rem 0.8rem',
                  borderRadius: '8px',
                  background: 'rgba(255,255,255,0.03)',
                  border: '1px solid var(--border)',
                  fontSize: '0.85rem',
                  color: 'var(--text-muted)',
                }}
              >
                {s}
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Player Performance</h2>
        <p>
          Per-player breakdowns — including movement distance, time in possession, and shooting
          zones — will appear here once a video or live session has been processed.
        </p>
      </div>
    </div>
  )
}
