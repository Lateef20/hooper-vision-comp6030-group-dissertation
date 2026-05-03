import { useEffect, useRef, useState } from 'react'
import './Replay.css'

function getSessions() {
  try {
    return JSON.parse(localStorage.getItem('hv_sessions') || '[]')
  } catch {
    return []
  }
}

export default function Replay() {
  const [sessions, setSessions] = useState([])
  const [selected, setSelected] = useState(null)
  const [videoError, setVideoError] = useState(false)
  const videoRef = useRef(null)

  useEffect(() => {
    setSessions(getSessions())
  }, [])

  const handleSelect = (session) => {
    setSelected(session)
    setVideoError(false)
  }

  const handleVideoError = () => {
    setVideoError(true)
  }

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
                    <span className="replay-session-name">{s.filename}</span>
                    <span className="replay-session-date">{formatDate(s.timestamp)}</span>
                  </div>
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
                src={`${import.meta.env.VITE_API_URL || 'http://localhost:8000'}/video/result/${selected.jobId}`}
              />
            </div>
          )}
        </main>

      </div>
    </div>
  )
}
