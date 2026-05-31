import { useEffect, useRef, useState } from 'react'
import client from '../api/client'
import VideoSettings, { defaultVideoSettings } from '../components/VideoSettings'

const POLL_INTERVAL_MS = 1000

export default function Upload() {
  const [file, setFile] = useState(null)
  const [jobId, setJobId] = useState(null)
  const [progress, setProgress] = useState({ status: null, frame: 0, total: 0 })
  const [downloadUrl, setDownloadUrl] = useState(null)
  const [streamUrl, setStreamUrl] = useState(null)
  const [error, setError] = useState(null)
  const [settings, setSettings] = useState(defaultVideoSettings)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)
  const inputRef = useRef(null)
  const pollRef = useRef(null)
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
          // Save session to localStorage for Replay page
          try {
            const sessions = JSON.parse(localStorage.getItem('hv_sessions') || '[]')
            sessions.unshift({
              jobId,
              filename: file?.name || 'video',
              timestamp: new Date().toISOString(),
              expiresAt: data.expires_at || null,
            })
            localStorage.setItem('hv_sessions', JSON.stringify(sessions.slice(0, 20)))
          } catch { /* silently ignore storage errors */ }
        } else if (data.status === 'error') {
          clearInterval(pollRef.current)
          setError(data.error || 'Processing failed on the server.')
        }
      } catch (err) {
        clearInterval(pollRef.current)
        setError('Lost contact with the server while polling for progress.')
      }
    }, POLL_INTERVAL_MS)

    return () => clearInterval(pollRef.current)
  }, [jobId])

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
    setProgress({ status: 'uploading', frame: 0, total: 0 })

    const form = new FormData()
    form.append('file', file)
    // Pass settings to backend so it knows what to render
    form.append('settings', JSON.stringify(settings))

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
  const isRunning = progress.status === 'uploading' ||
                    progress.status === 'queued' ||
                    progress.status === 'processing'

  const pct = progress.total > 0
    ? Math.round((progress.frame / progress.total) * 100)
    : null

  const statusLabel = (() => {
    switch (progress.status) {
      case 'uploading':   return 'Uploading…'
      case 'queued':      return 'Queued — waiting to start…'
      case 'processing':  return pct !== null
                            ? `Processing… ${progress.frame} / ${progress.total} frames (${pct}%)${elapsedSeconds > 0 ? ` · ${elapsedSeconds}s elapsed` : ''}`
                            : 'Processing…'
      case 'done':        return 'Done!'
      case 'error':       return 'Error'
      default:            return null
    }
  })()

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

      {/* Settings panel — only show before job starts */}
      {!isRunning && progress.status !== 'done' && (
        <VideoSettings settings={settings} onChange={setSettings} />
      )}

      {/* Progress bar */}
      {progress.status && progress.status !== 'done' && (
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
          <video
            src={streamUrl}
            controls
            playsInline
            style={{
              width: '100%',
              maxHeight: '480px',
              borderRadius: '8px',
              background: '#000',
              marginBottom: '0.75rem',
            }}
          />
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
        <p style={{ marginTop: '0.6rem', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
          Processed videos are stored temporarily and automatically deleted after 7 days.
          Download your annotated video before it expires.
        </p>
      </div>
    </div>
  )
}
