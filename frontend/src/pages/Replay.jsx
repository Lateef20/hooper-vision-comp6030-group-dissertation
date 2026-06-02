import { useEffect, useRef, useState } from 'react'
import client from '../api/client'
import { ShotBlock, ShotPagination, SummaryCard } from '../components/ShotPieces'
import './Replay.css'
import './ShotFeedback.css'

function loadOverrides() {
  try {
    return JSON.parse(localStorage.getItem('hv_overrides') || '{}')
  } catch {
    return {}
  }
}

function saveOverrides(overrides) {
  localStorage.setItem('hv_overrides', JSON.stringify(overrides))
}

export default function Replay() {
  const [sessions, setSessions] = useState([])
  const [loading, setLoading] = useState(true)
  const [selected, setSelected] = useState(null)
  const [videoError, setVideoError] = useState(false)
  const [editingId, setEditingId] = useState(null)
  const [editValue, setEditValue] = useState('')
  const [shotData, setShotData] = useState(null)
  const [shotLoading, setShotLoading] = useState(false)
  const [currentShotIndex, setCurrentShotIndex] = useState(0)
  const videoRef = useRef(null)

  const fetchSessions = async () => {
    setLoading(true)
    try {
      const { data } = await client.get('/video/sessions')
      const overrides = loadOverrides()
      const merged = data
        .filter(s => !overrides[s.jobId]?.deleted)
        .map(s => ({
          ...s,
          filename: overrides[s.jobId]?.filename ?? s.filename,
        }))
      setSessions(merged)
    } catch {
      setSessions([])
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    fetchSessions()
  }, [])

  const isExpired = (expiresAt) => expiresAt && new Date(expiresAt) <= new Date()

  const formatExpiry = (expiresAt) => {
    if (!expiresAt) return null
    const d = new Date(expiresAt)
    const now = new Date()
    if (d <= now) return { label: 'Expired', cls: 'expired' }
    const hoursLeft = (d - now) / 3_600_000
    if (hoursLeft < 24) return { label: `Expires in ${Math.round(hoursLeft)}h`, cls: 'expiring-soon' }
    return {
      label: `Expires ${d.toLocaleDateString('en-GB', { day: '2-digit', month: 'short' })}`,
      cls: '',
    }
  }

  const handleSelect = (session) => {
    if (editingId) return
    setSelected(session)
    setVideoError(isExpired(session.expiresAt))
    setCurrentShotIndex(0)
    setShotData(null)
    if (session.type === 'shot') {
      setShotLoading(true)
      client.get(`/shot/progress/${session.jobId}`)
        .then(({ data }) => {
          if (data.status === 'done') setShotData(data)
        })
        .catch(() => {})
        .finally(() => setShotLoading(false))
    }
  }

  const handleJump = (seconds) => {
    const v = videoRef.current
    if (!v) return
    v.currentTime = seconds
    v.pause()
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  const handleDelete = (jobId, e) => {
    e.stopPropagation()
    const overrides = loadOverrides()
    overrides[jobId] = { ...overrides[jobId], deleted: true }
    saveOverrides(overrides)
    const updated = sessions.filter(s => s.jobId !== jobId)
    setSessions(updated)
    if (selected?.jobId === jobId) setSelected(null)
  }

  const handleRenameStart = (jobId, currentName, e) => {
    e.stopPropagation()
    setEditingId(jobId)
    setEditValue(currentName)
  }

  const handleRenameCommit = (jobId) => {
    const trimmed = editValue.trim()
    if (!trimmed) { setEditingId(null); return }
    const overrides = loadOverrides()
    overrides[jobId] = { ...overrides[jobId], filename: trimmed }
    saveOverrides(overrides)
    const updated = sessions.map(s => s.jobId === jobId ? { ...s, filename: trimmed } : s)
    setSessions(updated)
    if (selected?.jobId === jobId) setSelected(prev => ({ ...prev, filename: trimmed }))
    setEditingId(null)
  }

  const handleRenameCancel = () => setEditingId(null)

  const handleVideoError = () => setVideoError(true)

  const formatDate = (iso) => {
    if (!iso) return ''
    const d = new Date(iso)
    return d.toLocaleDateString('en-GB', {
      day: '2-digit', month: 'short', year: 'numeric',
      hour: '2-digit', minute: '2-digit',
    })
  }

  return (
    <div className="page">
      <div className="page-header">
        <h1>Replay</h1>
        <p>Load and review annotated footage from past analysis sessions.</p>
      </div>

      <div className="replay-layout">

        {/* Sidebar — session list */}
        <aside className="replay-sidebar">
          <div className="replay-sidebar-header">
            <span className="replay-sidebar-title">Past Sessions</span>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
              <button
                className="replay-refresh-btn"
                onClick={fetchSessions}
                disabled={loading}
                title="Refresh sessions"
              >
                {loading ? '…' : '↻'}
              </button>
              <span className="replay-session-count">
                {sessions.length} {sessions.length === 1 ? 'session' : 'sessions'}
              </span>
            </div>
          </div>

          {loading ? (
            <div className="replay-empty">
              <p>Loading sessions…</p>
            </div>
          ) : sessions.length === 0 ? (
            <div className="replay-empty">
              <span className="replay-empty-icon">📂</span>
              <p>No sessions yet.</p>
              <p>Analyse a video on the Upload or Shot Feedback page to get started.</p>
            </div>
          ) : (
            <ul className="replay-session-list">
              {sessions.map((s) => {
                const expiry = s.expiresAt ? formatExpiry(s.expiresAt) : null
                return (
                <li
                  key={s.jobId}
                  className={`replay-session-item ${selected?.jobId === s.jobId ? 'active' : ''} ${isExpired(s.expiresAt) ? 'expired' : ''}`}
                  onClick={() => handleSelect(s)}
                >
                  <span className="replay-session-icon">{s.type === 'shot' ? '🏀' : '🎬'}</span>
                  <div className="replay-session-info">
                    {editingId === s.jobId ? (
                      <input
                        className="replay-rename-input"
                        value={editValue}
                        autoFocus
                        onChange={e => setEditValue(e.target.value)}
                        onBlur={() => handleRenameCommit(s.jobId)}
                        onKeyDown={e => {
                          if (e.key === 'Enter') handleRenameCommit(s.jobId)
                          if (e.key === 'Escape') handleRenameCancel()
                        }}
                        onClick={e => e.stopPropagation()}
                      />
                    ) : (
                      <span
                        className="replay-session-name"
                        onDoubleClick={e => handleRenameStart(s.jobId, s.filename, e)}
                        title="Double-click to rename"
                      >
                        {s.filename}
                      </span>
                    )}
                    <span className="replay-session-date">{formatDate(s.timestamp)}</span>
                    <span className="replay-session-type-badge">{s.type === 'shot' ? 'Shot Analysis' : 'Video Analysis'}</span>
                    {expiry && (
                      <span className={`replay-session-expiry ${expiry.cls}`}>{expiry.label}</span>
                    )}
                  </div>
                  <button
                    className="replay-session-delete"
                    onClick={e => handleDelete(s.jobId, e)}
                    title="Delete session"
                  >
                    ×
                  </button>
                </li>
                )
              })}
            </ul>
          )}
        </aside>

        {/* Main — video player */}
        <main className="replay-main">
          {!selected ? (
            <div className="replay-player-empty">
              <span className="replay-player-icon">▶</span>
              <p className="replay-player-empty-title">No session selected</p>
              <p className="replay-player-empty-sub">
                Choose a session from the left to load its annotated replay.
              </p>
            </div>
          ) : videoError ? (
            <div className="replay-player-empty">
              <span className="replay-player-icon">⚠</span>
              <p className="replay-player-empty-title">Video unavailable</p>
              <p className="replay-player-empty-sub">
                {isExpired(selected.expiresAt)
                  ? <>The annotated video for <strong>{selected.filename}</strong> has expired and been deleted. Re-upload and analyse the file to generate a new replay.</>
                  : <>The annotated video for <strong>{selected.filename}</strong> is no longer stored on the server. Re-upload and analyse the file to generate a new replay.</>
                }
              </p>
            </div>
          ) : (
            <div className="replay-player-wrap">
              <div className="replay-player-meta">
                <span className="replay-player-filename">{selected.filename}</span>
                <span className="replay-player-date">{formatDate(selected.timestamp)}</span>
              </div>
              {selected.type !== 'shot' && (() => {
                const s = selected.settings || {}
                const badges = []
                if (selected.teamMode) {
                  badges.push({ label: `Team Mode${selected.gameType ? ` · ${selected.gameType}` : ''}`, colour: 'orange' })
                  if (selected.jerseyColourMode) badges.push({ label: 'Jersey Auto-Detect', colour: 'orange' })
                }
                if (selected.travelDetection) badges.push({ label: 'Double Dribble Detection', colour: 'purple' })
                if (s.inferEveryFrame)         badges.push({ label: 'Full Accuracy', colour: 'blue' })
                if (s.boundingBoxes === false)  badges.push({ label: 'No Bounding Boxes', colour: 'muted' })
                if (s.labels === false)         badges.push({ label: 'No Labels', colour: 'muted' })
                if (s.skeleton)                badges.push({ label: 'Skeleton', colour: 'blue' })
                if (s.playerId)                badges.push({ label: 'Player ID', colour: 'blue' })
                if (s.ballTrail)               badges.push({ label: 'Ball Trail', colour: 'blue' })
                if (badges.length === 0) return null
                return (
                  <div className="replay-settings-strip">
                    {badges.map(b => (
                      <span key={b.label} className={`replay-settings-badge replay-settings-badge-${b.colour}`}>
                        {b.label}
                      </span>
                    ))}
                  </div>
                )
              })()}
              <video
                ref={videoRef}
                key={selected.jobId}
                className="replay-video"
                controls
                playsInline
                onError={handleVideoError}
                src={selected.type === 'shot'
                  ? `${client.defaults.baseURL}/shot/stream/${selected.jobId}`
                  : `${client.defaults.baseURL}/video/stream/${selected.jobId}`}
              />
              {selected.type === 'shot' && (
                <div className="replay-shot-cards">
                  {shotLoading && (
                    <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', padding: '1rem 0' }}>
                      Loading shot breakdown…
                    </p>
                  )}
                  {!shotLoading && shotData?.shots?.length > 0 && (() => {
                    const shots = shotData.shots
                    const idx   = Math.min(currentShotIndex, shots.length - 1)
                    return (
                      <>
                        {shotData.summary && <SummaryCard summary={shotData.summary} />}
                        {shots.length > 1 && (
                          <ShotPagination
                            shots={shots}
                            currentIndex={idx}
                            onSelect={setCurrentShotIndex}
                          />
                        )}
                        <ShotBlock
                          key={shots[idx].shot_index}
                          shot={shots[idx]}
                          onJump={handleJump}
                        />
                      </>
                    )
                  })()}
                  {!shotLoading && shotData && shotData.shots?.length === 0 && (
                    <p style={{ color: '#94a3b8', fontSize: '0.85rem', padding: '1rem 0' }}>
                      No shots were detected in this clip.
                    </p>
                  )}
                </div>
              )}
            </div>
          )}
        </main>

      </div>
    </div>
  )
}
