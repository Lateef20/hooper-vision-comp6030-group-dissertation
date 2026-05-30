import { useEffect, useRef, useState } from 'react'
import client, { waitForServer } from '../api/client'
import VideoSettings, { defaultVideoSettings } from '../components/VideoSettings'
import TeamScorePanel from '../components/TeamScorePanel'
import TeamSetup from './TeamSetup'
import './Upload.css'

const POLL_INTERVAL_MS = 1000
const GAME_TYPES = ['1v1', '2v2', '3v3', '4v4', '5v5']

export default function Upload() {
  const [file, setFile] = useState(null)
  const [jobId, setJobId] = useState(null)
  const [progress, setProgress] = useState({ status: null, frame: 0, total: 0 })
  const [downloadUrl, setDownloadUrl] = useState(null)
  const [streamUrl, setStreamUrl] = useState(null)
  const [error, setError] = useState(null)
  const [settings, setSettings] = useState(defaultVideoSettings)
  const [teamMode, setTeamMode] = useState(false)
  const [gameType, setGameType] = useState('3v3')
  const [jerseyColourMode, setJerseyColourMode] = useState(false)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const inputRef = useRef(null)
  const pollRef = useRef(null)
  const videoRef = useRef(null)
  const processingStartRef = useRef(null)

  // ── Polling ──────────────────────────────────────────────────────────────
  useEffect(() => {
    if (!jobId) return

    pollRef.current = setInterval(async () => {
      try {
        const { data } = await client.get(`/video/progress/${jobId}`)
        setProgress(data)

        if (data.status === 'done') {
          clearInterval(pollRef.current)
          setStreamUrl(`${client.defaults.baseURL}/video/stream/${jobId}`)
          setDownloadUrl(`${client.defaults.baseURL}/video/result/${jobId}`)
          try {
            const sessions = JSON.parse(localStorage.getItem('hv_sessions') || '[]')
            sessions.unshift({
              jobId,
              filename: file?.name || 'video',
              timestamp: new Date().toISOString(),
              expiresAt: data.expires_at || null,
              teamMode: !!data.team_mode,
            })
            localStorage.setItem('hv_sessions', JSON.stringify(sessions.slice(0, 20)))
          } catch { /* silently ignore storage errors */ }
        } else if (data.status === 'error') {
          clearInterval(pollRef.current)
          setError(data.error || 'Processing failed on the server.')
        }
      } catch {
        clearInterval(pollRef.current)
        setError('Lost contact with the server while polling for progress.')
      }
    }, POLL_INTERVAL_MS)

    return () => clearInterval(pollRef.current)
  }, [jobId, file?.name])

  // ── Elapsed timer (live counter during processing) ────────────────────────
  useEffect(() => {
    if (progress.status !== 'processing') return
    if (!processingStartRef.current) processingStartRef.current = Date.now()
    const timer = setInterval(() => {
      setElapsedSeconds(Math.round((Date.now() - processingStartRef.current) / 1000))
    }, 1000)
    return () => clearInterval(timer)
  }, [progress.status])

  // ── Handlers ─────────────────────────────────────────────────────────────
  const handleDrop = (e) => {
    e.preventDefault()
    const dropped = e.dataTransfer.files[0]
    if (dropped?.type.startsWith('video/')) setFile(dropped)
  }

  const handleChange = (e) => {
    const selected = e.target.files[0]
    if (selected) setFile(selected)
  }

  const handleClear = () => {
    clearInterval(pollRef.current)
    if (inputRef.current) inputRef.current.value = ''
    setFile(null)
    setJobId(null)
    setProgress({ status: null, frame: 0, total: 0 })
    setDownloadUrl(null)
    setStreamUrl(null)
    setError(null)
    setElapsedSeconds(0)
    processingStartRef.current = null
  }

  const handleCancel = async () => {
    clearInterval(pollRef.current)
    try {
      if (jobId) await client.delete(`/video/cancel/${jobId}`)
    } catch { /* ignore — we reset UI regardless */ }
    setJobId(null)
    setProgress({ status: null, frame: 0, total: 0 })
    setError(null)
  }

  const handleAnalyse = async () => {
    if (!file) return
    setError(null)
    setDownloadUrl(null)
    setProgress({ status: 'waiting_for_server', frame: 0, total: 0 })
    await waitForServer()
    setProgress({ status: 'uploading', frame: 0, total: 0 })

    const form = new FormData()
    form.append('file', file)
    form.append('settings', JSON.stringify(settings))
    form.append('team_mode', teamMode ? 'true' : 'false')
    if (teamMode) {
      form.append('game_type', gameType)
      form.append('jersey_colour_mode', jerseyColourMode ? 'true' : 'false')
    }

    try {
      const { data } = await client.post('/video/upload', form, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      setJobId(data.job_id)
    } catch (err) {
      setError(err?.response?.data?.detail || 'Upload failed.')
      setProgress({ status: null, frame: 0, total: 0 })
    }
  }

  // ── Derived UI state ──────────────────────────────────────────────────────
  const isRunning = ['waiting_for_server', 'uploading', 'queued', 'processing', 'scanning'].includes(progress.status)

  const isAwaitingSeeds = progress.status === 'awaiting_seeds'

  const pct = progress.total > 0
    ? Math.round((progress.frame / progress.total) * 100)
    : null

  const statusLabel = (() => {
    switch (progress.status) {
      case 'waiting_for_server': return 'Server starting up — please wait…'
      case 'uploading':       return 'Uploading…'
      case 'queued':          return 'Queued — waiting to start…'
      case 'scanning':        return pct !== null
                                  ? `Scanning players… ${pct}%`
                                  : 'Scanning players for team setup…'
      case 'awaiting_seeds':  return 'Player tracking ready — assign teams below'
      case 'processing':      return pct !== null
                                  ? `Processing… ${progress.frame} / ${progress.total} frames (${pct}%)${elapsedSeconds > 0 ? ` · ${elapsedSeconds}s elapsed` : ''}`
                                  : 'Processing…'
      case 'done':            return 'Done!'
      case 'error':           return 'Error'
      default:                return null
    }
  })()

  // ── Awaiting seeds branch ─────────────────────────────────────────────────
  if (isAwaitingSeeds && jobId) {
    return (
      <div className="page">
        {progress.auto_assign_fallback && (
          <div style={{
            background: 'rgba(251, 191, 36, 0.12)',
            border: '1px solid rgba(251, 191, 36, 0.4)',
            borderRadius: 8,
            padding: '0.6rem 0.9rem',
            marginBottom: '0.75rem',
            fontSize: '0.85rem',
            color: '#fbbf24',
          }}>
            Jersey colours too similar to auto-detect — please assign teams manually below.
          </div>
        )}
        <TeamSetup
          jobId={jobId}
          onSubmit={() => {
            // Optimistic — backend kicks the worker, our poll picks it up
            setProgress(p => ({ ...p, status: 'processing' }))
          }}
          onCancel={handleCancel}
        />
      </div>
    )
  }

  // ── Render ────────────────────────────────────────────────────────────────
  return (
    <div className="page">
      <div className="page-header">
        <h1>Upload Video</h1>
        <p>Upload a pre-recorded basketball game or training clip for AI-powered analysis.</p>
      </div>

      {/* Drop zone */}
      <div
        className="placeholder-zone"
        onDrop={!isRunning ? handleDrop : undefined}
        onDragOver={(e) => e.preventDefault()}
        onClick={!isRunning ? () => inputRef.current?.click() : undefined}
        style={{ cursor: isRunning ? 'default' : 'pointer', opacity: isRunning ? 0.6 : 1 }}
      >
        <span className="icon">📹</span>
        {file ? (
          <>
            <p style={{ color: 'var(--orange)', fontWeight: 600 }}>{file.name}</p>
            <p style={{ marginTop: '0.25rem' }}>{(file.size / 1024 / 1024).toFixed(1)} MB</p>
          </>
        ) : (
          <>
            <p>Drag &amp; drop a video file here, or click to browse</p>
            <p style={{ marginTop: '0.4rem', fontSize: '0.8rem' }}>Supports MP4, MOV, AVI</p>
          </>
        )}
        <input
          ref={inputRef}
          type="file"
          accept="video/*"
          style={{ display: 'none' }}
          onChange={handleChange}
        />
      </div>

      {/* Team-mode toggle + game type — only before run */}
      {!isRunning && progress.status !== 'done' && (
        <div className="upload-team-toggle">
          <label className="upload-toggle-row">
            <input
              type="checkbox"
              checked={teamMode}
              onChange={(e) => setTeamMode(e.target.checked)}
            />
            <span>Team mode (track teams + score)</span>
          </label>
          {teamMode && (
            <div className="upload-game-type">
              <span className="upload-game-type-label">Game type</span>
              <div className="upload-game-type-pills" role="radiogroup" aria-label="Game type">
                {GAME_TYPES.map(t => (
                  <button
                    key={t}
                    type="button"
                    role="radio"
                    aria-checked={t === gameType}
                    className={`upload-game-pill ${t === gameType ? 'upload-game-pill-active' : ''}`}
                    onClick={() => setGameType(t)}
                  >
                    {t}
                  </button>
                ))}
              </div>
            </div>
          )}
          {teamMode && (
            <label className="upload-toggle-row" style={{ marginTop: '0.5rem' }}>
              <input
                type="checkbox"
                checked={jerseyColourMode}
                onChange={(e) => setJerseyColourMode(e.target.checked)}
              />
              <span>
                Auto-detect teams by jersey colour
                <span style={{ fontSize: '0.78rem', color: 'var(--text-muted)', display: 'block' }}>
                  Works best when teams wear clearly different colours
                </span>
              </span>
            </label>
          )}
        </div>
      )}

      {/* Settings panel — only show before job starts */}
      {!isRunning && progress.status !== 'done' && !teamMode && (
        <VideoSettings settings={settings} onChange={setSettings} />
      )}

      {/* Progress bar */}
      {progress.status && progress.status !== 'done' && !isAwaitingSeeds && (
        <div>
          <p style={{ marginBottom: '0.4rem', fontSize: '0.85rem', color: 'var(--text-muted)' }}>
            {statusLabel}
          </p>
          <div style={{
            height: 10,
            background: 'var(--surface, #2d2d4e)',
            borderRadius: 999,
            overflow: 'hidden',
          }}>
            {pct !== null ? (
              <div style={{
                height: '100%',
                width: `${pct}%`,
                background: 'linear-gradient(90deg, #4f8ef7, #a855f7)',
                borderRadius: 999,
                transition: 'width 0.4s ease',
              }} />
            ) : (
              <div style={{
                height: '100%',
                width: '35%',
                background: 'linear-gradient(90deg, #4f8ef7, #a855f7)',
                borderRadius: 999,
                animation: 'hoops-slide 1.3s ease-in-out infinite',
              }} />
            )}
          </div>
        </div>
      )}

      {/* Success — video player + download */}
      {streamUrl && (
        <div>
          <p style={{ color: '#4ade80', marginBottom: '0.5rem' }}>Processing complete!</p>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.75rem' }}>
            {progress.processing_duration_seconds != null && (
              <span style={{ fontSize: '0.78rem', padding: '0.2rem 0.6rem', background: 'rgba(79,142,247,0.15)', color: '#4f8ef7', borderRadius: '999px', border: '1px solid rgba(79,142,247,0.3)' }}>
                {progress.processing_duration_seconds}s
              </span>
            )}
            {progress.total > 0 && (
              <span style={{ fontSize: '0.78rem', padding: '0.2rem 0.6rem', background: 'rgba(168,85,247,0.15)', color: '#a855f7', borderRadius: '999px', border: '1px solid rgba(168,85,247,0.3)' }}>
                {progress.total} frames
              </span>
            )}
            {progress.throughput_fps != null && (
              <span style={{ fontSize: '0.78rem', padding: '0.2rem 0.6rem', background: 'rgba(74,222,128,0.15)', color: '#4ade80', borderRadius: '999px', border: '1px solid rgba(74,222,128,0.3)' }}>
                {progress.throughput_fps} fps
              </span>
            )}
          </div>
          {progress.team_mode && progress.auto_assign_confidence != null && !progress.auto_assign_fallback && (
            <div style={{
              background: 'rgba(74, 222, 128, 0.1)',
              border: '1px solid rgba(74, 222, 128, 0.35)',
              borderRadius: 8,
              padding: '0.5rem 0.9rem',
              marginBottom: '0.75rem',
              fontSize: '0.82rem',
              color: '#4ade80',
            }}>
              Teams detected automatically by jersey colour (confidence: {progress.auto_assign_confidence.toFixed(2)})
            </div>
          )}
          <video
            ref={videoRef}
            src={streamUrl}
            controls
            style={{
              width: '100%',
              maxHeight: '480px',
              borderRadius: '8px',
              background: '#000',
              marginBottom: '0.75rem',
            }}
          />
          {progress.team_mode && progress.team_final_score && (
            <TeamScorePanel
              score={progress.team_final_score}
              stats={progress.team_stats}
              shotLog={progress.team_shot_log ?? []}
              autoAssigned={!!progress.auto_assign_confidence && !progress.auto_assign_fallback}
              onSeek={(t) => {
                if (videoRef.current) {
                  videoRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' })
                  videoRef.current.currentTime = t
                }
              }}
            />
          )}
          {downloadUrl && (
            <a
              href={downloadUrl}
              download="annotated_output.mp4"
              className="btn btn-primary"
              style={{ textDecoration: 'none', display: 'inline-block' }}
            >
              Download Annotated Video
            </a>
          )}
        </div>
      )}

      {/* Error message */}
      {error && (
        <p style={{ color: '#f87171' }}>{error}</p>
      )}

      {/* Action buttons */}
      <div style={{ display: 'flex', gap: '0.75rem' }}>
        <button
          className="btn btn-primary"
          disabled={!file || isRunning}
          onClick={handleAnalyse}
        >
          {isRunning ? 'Analysing…' : 'Analyse Video'}
        </button>
        {isRunning && (
          <button className="btn btn-secondary" onClick={handleCancel}>
            Cancel
          </button>
        )}
        {file && !isRunning && (
          <button className="btn btn-secondary" onClick={handleClear}>
            Clear
          </button>
        )}
        {(progress.status === 'done' || progress.status === 'error') && (
          <button className="btn btn-secondary" onClick={handleClear}>
            Upload Another
          </button>
        )}
      </div>

      <div className="card">
        <h2>What happens after upload?</h2>
        <p>
          The video is sent to the Hooper Vision backend where a YOLO-based computer vision model
          detects players, tracks the ball, and extracts per-frame statistics. You can track
          real-time frame progress above while the server processes your clip.
        </p>
        {teamMode && (
          <p style={{ marginTop: '0.4rem' }}>
            <strong>Team mode:</strong> after a quick scan, you&rsquo;ll see a frame from the video
            with player bounding boxes. Tap each player to assign them to Team A or Team B,
            then the full game is analysed with running scores.
          </p>
        )}
        <p style={{ marginTop: '0.6rem', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
          Processed videos are stored temporarily and automatically deleted after 7 days.
          Download your annotated video before it expires.
        </p>
      </div>
    </div>
  )
}


