import { useEffect, useRef, useState } from 'react'
import client from '../api/client'
import './ShotFeedback.css'

const POLL_INTERVAL_MS = 1500

// ── Arc diagram SVG ───────────────────────────────────────────────────────────
function ArcDiagram({ angleDeg, rating }) {
  const R   = 68
  const cx  = 90
  const cy  = 90   // centre at bottom of 90×90 viewbox

  const ratingColour = {
    good:       '#22c55e',
    too_flat:   '#eab308',
    too_steep:  '#ef4444',
    unknown:    '#94a3b8',
  }
  const lineColour = ratingColour[rating] || '#94a3b8'

  // Good-zone arc from 38° to 60° (measured from horizontal = 0°)
  const toXY = (deg) => {
    const r = (deg * Math.PI) / 180
    return { x: cx + R * Math.cos(r), y: cy - R * Math.sin(r) }
  }
  const z1  = toXY(38)
  const z2  = toXY(60)
  const tip = angleDeg != null ? toXY(angleDeg) : null

  return (
    <svg viewBox="0 0 180 100" className="sf-arc-svg" aria-label={`Arc diagram — ${angleDeg ?? '?'}°`}>
      {/* Full background semicircle */}
      <path
        d={`M ${cx - R} ${cy} A ${R} ${R} 0 0 1 ${cx + R} ${cy}`}
        fill="none" stroke="#334155" strokeWidth="2"
      />
      {/* Horizontal baseline */}
      <line x1={cx - R} y1={cy} x2={cx + R} y2={cy} stroke="#334155" strokeWidth="1" />

      {/* Good-zone band (38–60°) */}
      <path
        d={`M ${z1.x} ${z1.y} A ${R} ${R} 0 0 0 ${z2.x} ${z2.y}`}
        fill="none" stroke="#22c55e" strokeWidth="8" strokeOpacity="0.25"
      />
      <path
        d={`M ${z1.x} ${z1.y} A ${R} ${R} 0 0 0 ${z2.x} ${z2.y}`}
        fill="none" stroke="#22c55e" strokeWidth="2" strokeOpacity="0.6"
      />

      {/* Release angle line */}
      {tip && (
        <>
          <line
            x1={cx} y1={cy} x2={tip.x} y2={tip.y}
            stroke={lineColour} strokeWidth="2.5" strokeLinecap="round"
          />
          <circle cx={tip.x} cy={tip.y} r="4" fill={lineColour} />
        </>
      )}

      {/* Angle label */}
      <text x={cx} y={cy + 14} textAnchor="middle" fontSize="11" fill="#94a3b8">
        0°
      </text>
      <text x={cx - R - 4} y={cy + 14} textAnchor="end" fontSize="9" fill="#94a3b8">
        90°
      </text>
      <text x={cx + R + 4} y={cy + 14} textAnchor="start" fontSize="9" fill="#94a3b8">
        90°
      </text>
    </svg>
  )
}

// ── Rating / outcome badges ───────────────────────────────────────────────────
const RATING_META = {
  good:      { label: 'Good Arc',   cls: 'sf-badge-green'  },
  too_flat:  { label: 'Too Flat',   cls: 'sf-badge-yellow' },
  too_steep: { label: 'Too Steep',  cls: 'sf-badge-red'    },
  unknown:   { label: 'Unknown',    cls: 'sf-badge-grey'   },
}

const OUTCOME_META = {
  make:    { label: 'MAKE',    cls: 'sf-badge-green' },
  miss:    { label: 'MISS',    cls: 'sf-badge-red'   },
  unknown: { label: 'Unknown', cls: 'sf-badge-grey'  },
}

function Badge({ meta }) {
  return <span className={`sf-badge ${meta.cls}`}>{meta.label}</span>
}

// ── Stats panel ───────────────────────────────────────────────────────────────
function StatsPanel({ stats }) {
  const ratingMeta  = RATING_META[stats.arc_rating]  || RATING_META.unknown
  const outcomeMeta = OUTCOME_META[stats.shot_outcome] || OUTCOME_META.unknown

  return (
    <div className="sf-stats-card">
      <h2 className="sf-stats-title">Shot Analysis</h2>

      {/* Arc angle + diagram */}
      <div className="sf-arc-section">
        <ArcDiagram angleDeg={stats.release_angle_deg} rating={stats.arc_rating} />
        <div className="sf-arc-info">
          <div className="sf-angle-num">
            {stats.release_angle_deg != null ? `${stats.release_angle_deg.toFixed(0)}°` : '—'}
          </div>
          <div className="sf-angle-label">Release angle</div>
          <Badge meta={ratingMeta} />
        </div>
      </div>

      {/* Shot outcome */}
      <div className="sf-stat-row">
        <span className="sf-stat-label">Shot Outcome</span>
        <Badge meta={outcomeMeta} />
      </div>

      {/* Secondary stats */}
      <div className="sf-stat-row">
        <span className="sf-stat-label">Ball Detected</span>
        <span className="sf-stat-value">{stats.ball_detections} frames</span>
      </div>
      <div className="sf-stat-row">
        <span className="sf-stat-label">Hoop Detected</span>
        <span className="sf-stat-value">{stats.hoop_detected ? 'Yes' : 'No'}</span>
      </div>
      <div className="sf-stat-row">
        <span className="sf-stat-label">Frames Analysed</span>
        <span className="sf-stat-value">{stats.frames_analysed}</span>
      </div>

      {/* Feedback */}
      {stats.feedback?.length > 0 && (
        <div className="sf-feedback">
          <p className="sf-feedback-title">Coaching Notes</p>
          <ul className="sf-feedback-list">
            {stats.feedback.map((f, i) => (
              <li key={i}>{f}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

// ── Main page ─────────────────────────────────────────────────────────────────
export default function ShotFeedback() {
  const [file, setFile]         = useState(null)
  const [jobId, setJobId]       = useState(null)
  const [status, setStatus]     = useState(null)   // queued | processing | done | error
  const [stats, setStats]       = useState(null)
  const [streamUrl, setStreamUrl] = useState(null)
  const [downloadUrl, setDownloadUrl] = useState(null)
  const [error, setError]       = useState(null)

  const inputRef = useRef(null)
  const pollRef  = useRef(null)

  // ── Polling ──────────────────────────────────────────────────────────────
  useEffect(() => {
    if (!jobId) return

    pollRef.current = setInterval(async () => {
      try {
        const { data } = await client.get(`/shot/progress/${jobId}`)
        setStatus(data.status)

        if (data.status === 'done') {
          clearInterval(pollRef.current)
          setStats(data.stats)
          setStreamUrl(`${client.defaults.baseURL}/shot/stream/${jobId}`)
          setDownloadUrl(`${client.defaults.baseURL}/shot/result/${jobId}`)
        } else if (data.status === 'error') {
          clearInterval(pollRef.current)
          setError(data.error || 'Analysis failed on the server.')
        }
      } catch {
        clearInterval(pollRef.current)
        setError('Lost contact with the server.')
      }
    }, POLL_INTERVAL_MS)

    return () => clearInterval(pollRef.current)
  }, [jobId])

  // ── Handlers ─────────────────────────────────────────────────────────────
  const handleDrop = (e) => {
    e.preventDefault()
    const f = e.dataTransfer.files[0]
    if (f?.type.startsWith('video/')) setFile(f)
  }

  const handleChange = (e) => {
    if (e.target.files[0]) setFile(e.target.files[0])
  }

  const handleClear = () => {
    clearInterval(pollRef.current)
    setFile(null); setJobId(null); setStatus(null)
    setStats(null); setStreamUrl(null); setDownloadUrl(null); setError(null)
  }

  const handleAnalyse = async () => {
    if (!file) return
    setError(null); setStats(null); setStreamUrl(null)
    setStatus('uploading')

    const form = new FormData()
    form.append('file', file)

    try {
      const { data } = await client.post('/shot/upload', form, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      setJobId(data.job_id)
    } catch (err) {
      setError(err?.response?.data?.detail || 'Upload failed.')
      setStatus(null)
    }
  }

  // ── Derived state ─────────────────────────────────────────────────────────
  const isRunning = ['uploading', 'queued', 'processing'].includes(status)

  const statusLabel = {
    uploading:  'Uploading…',
    queued:     'Queued — waiting to start…',
    processing: 'Analysing shot arc…',
    done:       'Done!',
    error:      'Error',
  }[status] ?? null

  // ── Render ────────────────────────────────────────────────────────────────
  return (
    <div className="page">
      <div className="page-header">
        <h1>Shot Feedback</h1>
        <p>
          Upload a clip of someone taking a shot — HoopsAI will track the ball,
          fit the arc, and give you coaching feedback on release angle and shot outcome.
        </p>
      </div>

      {/* Drop zone */}
      <div
        className="placeholder-zone"
        onDrop={!isRunning ? handleDrop : undefined}
        onDragOver={(e) => e.preventDefault()}
        onClick={!isRunning ? () => inputRef.current?.click() : undefined}
        style={{ cursor: isRunning ? 'default' : 'pointer', opacity: isRunning ? 0.6 : 1 }}
      >
        <span className="icon">🏀</span>
        {file ? (
          <>
            <p style={{ color: 'var(--orange)', fontWeight: 600 }}>{file.name}</p>
            <p style={{ marginTop: '0.25rem' }}>{(file.size / 1024 / 1024).toFixed(1)} MB</p>
          </>
        ) : (
          <>
            <p>Drag &amp; drop a shot clip here, or click to browse</p>
            <p style={{ marginTop: '0.4rem', fontSize: '0.8rem' }}>
              Supports MP4, MOV, AVI · Best results with a clear view of the ball and hoop
            </p>
          </>
        )}
        <input
          ref={inputRef} type="file" accept="video/*"
          style={{ display: 'none' }} onChange={handleChange}
        />
      </div>

      {/* Progress indicator */}
      {isRunning && (
        <div>
          <p style={{ marginBottom: '0.4rem', fontSize: '0.85rem', color: 'var(--text-muted)' }}>
            {statusLabel}
          </p>
          <div style={{ height: 10, background: 'var(--surface, #2d2d4e)', borderRadius: 999, overflow: 'hidden' }}>
            <div style={{
              height: '100%', width: '40%',
              background: 'linear-gradient(90deg, #f97316, #a855f7)',
              borderRadius: 999,
              animation: 'hoops-slide 1.3s ease-in-out infinite',
            }} />
          </div>
        </div>
      )}

      {/* Results */}
      {status === 'done' && stats && (
        <div className="sf-results">
          <div className="sf-video-col">
            <p style={{ color: '#4ade80', marginBottom: '0.75rem', fontSize: '0.875rem' }}>
              Analysis complete!
            </p>
            <video
              src={streamUrl}
              controls
              className="sf-video"
            />
            {downloadUrl && (
              <a
                href={downloadUrl}
                download="shot_analysis.mp4"
                className="btn btn-secondary"
                style={{ textDecoration: 'none', display: 'inline-block', marginTop: '0.75rem' }}
              >
                Download Annotated Clip
              </a>
            )}
          </div>

          <StatsPanel stats={stats} />
        </div>
      )}

      {/* Error */}
      {error && <p style={{ color: '#f87171' }}>{error}</p>}

      {/* Action buttons */}
      <div style={{ display: 'flex', gap: '0.75rem' }}>
        <button
          className="btn btn-primary"
          disabled={!file || isRunning}
          onClick={handleAnalyse}
        >
          {isRunning ? 'Analysing…' : 'Analyse Shot'}
        </button>
        {file && !isRunning && (
          <button className="btn btn-secondary" onClick={handleClear}>Clear</button>
        )}
        {(status === 'done' || status === 'error') && (
          <button className="btn btn-secondary" onClick={handleClear}>Analyse Another</button>
        )}
      </div>

      <div className="card">
        <h2>How it works</h2>
        <p>
          HoopsAI detects the ball in every frame, fits a parabolic arc to the trajectory,
          and measures the release angle at the moment of release. The ideal range for most
          shots is <strong>45–55°</strong> — enough arc to give the ball a large window into
          the hoop without being too steep to control. The hoop position is used to predict
          a make or miss.
        </p>
      </div>
    </div>
  )
}
