import { useEffect, useRef, useState } from 'react'
import './Replay.css'

function getSessions() {
  try {
    return JSON.parse(localStorage.getItem('hv_sessions') || '[]')
  } catch {
    return []
  }
}

function saveSessions(sessions) {
  localStorage.setItem('hv_sessions', JSON.stringify(sessions))
}

export default function Replay() {
  const [sessions, setSessions] = useState([])
  const [selected, setSelected] = useState(null)
  const [videoError, setVideoError] = useState(false)
  const [editingId, setEditingId] = useState(null)
  const [editValue, setEditValue] = useState('')
  const videoRef = useRef(null)

  useEffect(() => {
    setSessions(getSessions())
  }, [])

  const handleSelect = (session) => {
    if (editingId) return
    setSelected(session)
    setVideoError(false)
  }

  const handleDelete = (jobId, e) => {
    e.stopPropagation()
    const updated = sessions.filter(s => s.jobId !== jobId)
    saveSessions(updated)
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
    if (!trimmed) {
      setEditingId(null)
      return
    }
    const updated = sessions.map(s =>
      s.jobId === jobId ? { ...s, filename: trimmed } : s
    )
    saveSessions(updated)
    setSessions(updated)
    if (selected?.jobId === jobId) setSelected(prev => ({ ...prev, filename: trimmed }))
    setEditingId(null)
  }

  const handleRenameCancel = () => setEditingId(null)

  const handleVideoError = () => setVideoError(true)

  const formatDate = (iso) => {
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
            <span className="replay-session-count">
              {sessions.length} {sessions.length === 1 ? 'session' : 'sessions'}
            </span>
          </div>

          {sessions.length === 0 ? (
            <div className="replay-empty">
              <span className="replay-empty-icon">📂</span>
              <p>No sessions yet.</p>
              <p>Analyse a video on the Upload page to get started.</p>
            </div>
          ) : (
            <ul className="replay-session-list">
              {sessions.map((s) => (
                <li
                  key={s.jobId}
                  className={`replay-session-item ${selected?.jobId === s.jobId ? 'active' : ''}`}
                  onClick={() => handleSelect(s)}
                >
                  <span className="replay-session-icon">🎬</span>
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
                  </div>
                  <button
                    className="replay-session-delete"
                    onClick={e => handleDelete(s.jobId, e)}
                    title="Delete session"
                  >
                    ×
                  </button>
                </li>
              ))}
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
                The annotated video for <strong>{selected.filename}</strong> is no longer stored
                on the server. Re-upload and analyse the file to generate a new replay.
              </p>
            </div>
          ) : (
            <div className="replay-player-wrap">
              <div className="replay-player-meta">
                <span className="replay-player-filename">{selected.filename}</span>
                <span className="replay-player-date">{formatDate(selected.timestamp)}</span>
              </div>
              <video
                ref={videoRef}
                key={selected.jobId}
                className="replay-video"
                controls
                onError={handleVideoError}
                src={`${import.meta.env.VITE_API_URL || 'http://localhost:8000'}/video/stream/${selected.jobId}`}
              />
            </div>
          )}
        </main>

      </div>
    </div>
  )
}
