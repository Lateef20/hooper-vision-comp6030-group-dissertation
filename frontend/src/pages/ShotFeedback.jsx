import { useEffect, useRef, useState } from 'react'
import client from '../api/client'
import './ShotFeedback.css'

// Counts up from 0 to target value over ~600ms
function useCountUp(target) {
  const [value, setValue] = useState(0)
  useEffect(() => {
    if (target == null) return
    setValue(0)
    const duration = 600
    const steps    = 30
    const step     = target / steps
    let current    = 0
    const id = setInterval(() => {
      current += step
      if (current >= target) { setValue(target); clearInterval(id) }
      else setValue(Math.round(current))
    }, duration / steps)
    return () => clearInterval(id)
  }, [target])
  return target == null ? null : value
}

const POLL_INTERVAL_MS = 1500

// ── Arc diagram SVG ───────────────────────────────────────────────────────────
function ArcDiagram({ angleDeg, rating }) {
  const R  = 68
  const cx = 90
  const cy = 90

  const ratingColour = {
    good:      '#22c55e',
    too_flat:  '#eab308',
    too_steep: '#ef4444',
    unknown:   '#94a3b8',
  }
  const lineColour = ratingColour[rating] || '#94a3b8'

  const toXY = (deg) => {
    const r = (deg * Math.PI) / 180
    return { x: cx + R * Math.cos(r), y: cy - R * Math.sin(r) }
  }
  const z1  = toXY(38)
  const z2  = toXY(60)
  const tip = angleDeg != null ? toXY(angleDeg) : null

  return (
    <svg viewBox="0 0 180 100" className="sf-arc-svg" aria-label={`Arc diagram — ${angleDeg ?? '?'}°`}>
      <path d={`M ${cx - R} ${cy} A ${R} ${R} 0 0 1 ${cx + R} ${cy}`}
            fill="none" stroke="#334155" strokeWidth="2" />
      <line x1={cx - R} y1={cy} x2={cx + R} y2={cy} stroke="#334155" strokeWidth="1" />
      <path d={`M ${z1.x} ${z1.y} A ${R} ${R} 0 0 0 ${z2.x} ${z2.y}`}
            fill="none" stroke="#22c55e" strokeWidth="8" strokeOpacity="0.25" />
      <path d={`M ${z1.x} ${z1.y} A ${R} ${R} 0 0 0 ${z2.x} ${z2.y}`}
            fill="none" stroke="#22c55e" strokeWidth="2" strokeOpacity="0.6" />
      {tip && (
        <>
          <line x1={cx} y1={cy} x2={tip.x} y2={tip.y}
                stroke={lineColour} strokeWidth="2.5" strokeLinecap="round" />
          <circle cx={tip.x} cy={tip.y} r="4" fill={lineColour} />
        </>
      )}
      <text x={cx}         y={cy + 14} textAnchor="middle" fontSize="11" fill="#94a3b8">0°</text>
      <text x={cx - R - 4} y={cy + 14} textAnchor="end"    fontSize="9"  fill="#94a3b8">90°</text>
      <text x={cx + R + 4} y={cy + 14} textAnchor="start"  fontSize="9"  fill="#94a3b8">0°</text>
    </svg>
  )
}

// ── Badges ────────────────────────────────────────────────────────────────────
const RATING_META = {
  good:      { label: 'Good Arc',  cls: 'sf-badge-green'  },
  too_flat:  { label: 'Too Flat',  cls: 'sf-badge-yellow' },
  too_steep: { label: 'Too Steep', cls: 'sf-badge-red'    },
  unknown:   { label: 'Unknown',   cls: 'sf-badge-grey'   },
}
const OUTCOME_META = {
  make:    { label: 'MAKE',    cls: 'sf-badge-green' },
  miss:    { label: 'MISS',    cls: 'sf-badge-red'   },
  unknown: { label: 'Unknown', cls: 'sf-badge-grey'  },
}
function Badge({ meta }) {
  return <span className={`sf-badge ${meta.cls}`}>{meta.label}</span>
}
function elbowMeta(deg) {
  if (deg == null) return { label: '—',           cls: 'sf-badge-grey'   }
  if (deg < 70)    return { label: 'Too Bent',     cls: 'sf-badge-yellow' }
  if (deg > 120)   return { label: 'Too Straight', cls: 'sf-badge-yellow' }
  return               { label: 'Good',          cls: 'sf-badge-green'  }
}

// ── Summary card ──────────────────────────────────────────────────────────────
function SummaryCard({ summary }) {
  const { total_shots, makes, misses, make_pct, avg_release_angle } = summary

  return (
    <div className="sf-summary-card">
      <h2 className="sf-summary-title">Session Summary</h2>
      <div className="sf-summary-stats">
        <div className="sf-summary-big">
          <span className="sf-summary-num">{makes}/{total_shots}</span>
          <span className="sf-summary-label">shots made</span>
        </div>
        {make_pct != null && (
          <div className="sf-summary-big">
            <span className="sf-summary-num">{make_pct}%</span>
            <span className="sf-summary-label">field goal %</span>
          </div>
        )}
        {avg_release_angle != null && (
          <div className="sf-summary-big">
            <span className="sf-summary-num">{avg_release_angle}°</span>
            <span className="sf-summary-label">avg release angle</span>
          </div>
        )}
        {misses > 0 && (
          <div className="sf-summary-big">
            <span className="sf-summary-num">{misses}</span>
            <span className="sf-summary-label">miss{misses !== 1 ? 'es' : ''}</span>
          </div>
        )}
      </div>
    </div>
  )
}

// ── Timing section with count-up animation ────────────────────────────────────
function TimingSection({ setupDuration, jumpToRelease, airborne }) {
  const animSetup    = useCountUp(setupDuration)
  const animJump     = useCountUp(jumpToRelease)
  const animAirborne = useCountUp(airborne)
  return (
    <div className="sf-section">
      <p className="sf-section-title">Shot Timing</p>
      {setupDuration != null && (
        <div className="sf-stat-row">
          <span className="sf-stat-label">Setup</span>
          <span className="sf-stat-value">{animSetup}ms</span>
        </div>
      )}
      {airborne != null && (
        <div className="sf-stat-row">
          <span className="sf-stat-label">Air Time</span>
          <span className="sf-stat-value">{animAirborne}ms</span>
        </div>
      )}
      {jumpToRelease != null && (
        <div className="sf-stat-row">
          <span className="sf-stat-label">Jump → Release</span>
          <span className="sf-stat-value">{animJump}ms</span>
        </div>
      )}
    </div>
  )
}

// ── Per-shot stats panel ──────────────────────────────────────────────────────
function StatsPanel({ stats }) {
  const ratingMeta  = RATING_META[stats.arc_rating]   || RATING_META.unknown
  const outcomeMeta = OUTCOME_META[stats.shot_outcome] || OUTCOME_META.unknown
  const hasPose     = stats.elbow_angle_deg != null || stats.follow_through_detected != null
  const allFeedback = [...(stats.feedback || []), ...(stats.pose_feedback || [])]

  return (
    <div className="sf-stats-card">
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

      {/* Body mechanics */}
      {hasPose && (
        <div className="sf-section">
          <p className="sf-section-title">Body Mechanics</p>
          {stats.elbow_angle_deg != null && (
            <div className="sf-stat-row">
              <span className="sf-stat-label">Elbow Angle</span>
              <span className="sf-stat-value sf-stat-inline">
                {stats.elbow_angle_deg.toFixed(0)}°
                <Badge meta={elbowMeta(stats.elbow_angle_deg)} />
              </span>
            </div>
          )}
          {stats.release_height_pct != null && (
            <div className="sf-stat-row">
              <span className="sf-stat-label">Release Height</span>
              <span className="sf-stat-value">{(stats.release_height_pct * 100).toFixed(0)}% from top</span>
            </div>
          )}
          {stats.follow_through_detected != null && (
            <div className="sf-stat-row">
              <span className="sf-stat-label">Follow-Through</span>
              <Badge meta={
                stats.follow_through_detected
                  ? { label: 'Detected',     cls: 'sf-badge-green'  }
                  : { label: 'Not Detected', cls: 'sf-badge-yellow' }
              } />
            </div>
          )}
        </div>
      )}

      {/* Shot timing */}
      {(stats.setup_duration_ms != null || stats.jump_to_release_ms != null || stats.time_airborne_ms != null) && (
        <TimingSection
          setupDuration={stats.setup_duration_ms}
          jumpToRelease={stats.jump_to_release_ms}
          airborne={stats.time_airborne_ms}
        />
      )}

      {/* Coaching notes */}
      {allFeedback.length > 0 && (
        <div className="sf-feedback">
          <p className="sf-feedback-title">Coaching Notes</p>
          <ul className="sf-feedback-list">
            {allFeedback.map((f, i) => <li key={i}>{f}</li>)}
          </ul>
        </div>
      )}
    </div>
  )
}

// ── Duration formatter ────────────────────────────────────────────────────────
function fmtDuration(sec) {
  const m = Math.floor(sec / 60).toString().padStart(2, '0')
  const s = (sec % 60).toString().padStart(2, '0')
  return `${m}:${s}`
}

// ── Main page ─────────────────────────────────────────────────────────────────
export default function ShotFeedback() {
  // ── Job state ─────────────────────────────────────────────────────────
  const [jobId,       setJobId]       = useState(null)
  const [status,      setStatus]      = useState(null)
  const [progress,    setProgress]    = useState({ frame: 0, total: 0, phase: 'scanning' })
  const [shots,       setShots]       = useState([])
  const [summary,     setSummary]     = useState(null)
  const [streamUrl,   setStreamUrl]   = useState(null)
  const [downloadUrl, setDownloadUrl] = useState(null)
  const [error,       setError]       = useState(null)

  // ── Mode & file ───────────────────────────────────────────────────────
  const [mode, setMode] = useState('file')
  const [file, setFile] = useState(null)

  // ── Camera state ──────────────────────────────────────────────────────
  const [cameraDevices,     setCameraDevices]     = useState([])
  const [selectedDeviceId,  setSelectedDeviceId]  = useState('')
  const [stream,            setStream]            = useState(null)
  const [isRecording,       setIsRecording]       = useState(false)
  const [recordingDuration, setRecordingDuration] = useState(0)
  const [cameraError,       setCameraError]       = useState(null)

  const previewRef       = useRef(null)
  const streamRef        = useRef(null)
  const mediaRecorderRef = useRef(null)
  const chunksRef        = useRef([])
  const durationTimerRef = useRef(null)
  const inputRef         = useRef(null)
  const pollRef          = useRef(null)

  useEffect(() => { streamRef.current = stream }, [stream])

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach(t => t.stop())
      clearInterval(durationTimerRef.current)
      clearInterval(pollRef.current)
    }
  }, [])

  // ── Camera init ───────────────────────────────────────────────────────
  useEffect(() => {
    if (mode !== 'camera') return
    let cancelled = false
    const init = async () => {
      setCameraError(null)
      try {
        const s = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: 'environment' } }, audio: false,
        })
        if (cancelled) { s.getTracks().forEach(t => t.stop()); return }
        setStream(s)
        if (previewRef.current) previewRef.current.srcObject = s
        const all = await navigator.mediaDevices.enumerateDevices()
        if (cancelled) return
        const vd = all.filter(d => d.kind === 'videoinput')
        setCameraDevices(vd)
        setSelectedDeviceId(s.getVideoTracks()[0]?.getSettings()?.deviceId || vd[0]?.deviceId || '')
      } catch (err) {
        if (!cancelled) setCameraError('Camera access denied: ' + err.message)
      }
    }
    init()
    return () => { cancelled = true }
  }, [mode])

  useEffect(() => {
    if (previewRef.current && stream) previewRef.current.srcObject = stream
  }, [stream])

  // ── Polling ───────────────────────────────────────────────────────────
  useEffect(() => {
    if (!jobId) return
    pollRef.current = setInterval(async () => {
      try {
        const { data } = await client.get(`/shot/progress/${jobId}`)
        setStatus(data.status)
        setProgress({ frame: data.frame ?? 0, total: data.total ?? 0, phase: data.phase ?? 'scanning' })
        if (data.status === 'done') {
          clearInterval(pollRef.current)
          setShots(data.shots || [])
          setSummary(data.summary || null)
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

  // ── Upload helper ─────────────────────────────────────────────────────
  const uploadAndAnalyse = async (uploadFile) => {
    setError(null); setShots([]); setSummary(null); setStreamUrl(null)
    setStatus('uploading')
    const form = new FormData()
    form.append('file', uploadFile)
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

  // ── File mode ─────────────────────────────────────────────────────────
  const handleDrop    = (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f?.type.startsWith('video/')) setFile(f) }
  const handleChange  = (e) => { if (e.target.files[0]) setFile(e.target.files[0]) }
  const handleAnalyse = ()  => { if (file) uploadAndAnalyse(file) }

  // ── Camera mode ───────────────────────────────────────────────────────
  const handleDeviceChange = async (deviceId) => {
    setSelectedDeviceId(deviceId)
    streamRef.current?.getTracks().forEach(t => t.stop())
    try {
      const s = await navigator.mediaDevices.getUserMedia({ video: { deviceId: { exact: deviceId } }, audio: false })
      setStream(s)
    } catch (err) { setCameraError('Could not switch camera: ' + err.message) }
  }

  const startRecording = () => {
    if (!stream) return
    chunksRef.current = []
    const mimeType = MediaRecorder.isTypeSupported('video/mp4;codecs=avc1') ? 'video/mp4;codecs=avc1' : 'video/webm'
    const mr = new MediaRecorder(stream, { mimeType })
    mr.ondataavailable = (e) => { if (e.data.size > 0) chunksRef.current.push(e.data) }
    mr.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: mimeType })
      const ext  = mimeType.includes('mp4') ? '.mp4' : '.webm'
      uploadAndAnalyse(new File([blob], `shot_camera${ext}`, { type: mimeType }))
    }
    mr.start(100)
    mediaRecorderRef.current = mr
    setIsRecording(true); setRecordingDuration(0)
    durationTimerRef.current = setInterval(() => setRecordingDuration(d => d + 1), 1000)
  }

  const stopRecording = () => {
    clearInterval(durationTimerRef.current)
    mediaRecorderRef.current?.stop()
    setIsRecording(false)
  }

  // ── Mode switch ───────────────────────────────────────────────────────
  const switchMode = (newMode) => {
    if (newMode === mode) return
    if (isRecording) { clearInterval(durationTimerRef.current); mediaRecorderRef.current?.stop(); setIsRecording(false) }
    if (newMode === 'file') { streamRef.current?.getTracks().forEach(t => t.stop()); setStream(null); setCameraDevices([]); setSelectedDeviceId('') }
    setMode(newMode); setRecordingDuration(0); setCameraError(null)
  }

  // ── Clear ─────────────────────────────────────────────────────────────
  const handleClear = () => {
    clearInterval(pollRef.current)
    setFile(null); setJobId(null); setStatus(null)
    setProgress({ frame: 0, total: 0, phase: 'scanning' })
    setShots([]); setSummary(null); setStreamUrl(null); setDownloadUrl(null)
    setError(null); setCameraError(null)
  }

  // ── Derived ───────────────────────────────────────────────────────────
  const isRunning = ['uploading', 'queued', 'processing'].includes(status)
  const isDone    = status === 'done'
  const isIdle    = !isRunning && !isDone && status !== 'error'

  const pct = progress.total > 0 ? Math.round((progress.frame / progress.total) * 100) : null

  const phaseLabel = {
    scanning:   'Scanning',
    pose:       'Pose analysis',
    annotating: 'Annotating',
    no_shots:   'No shots detected',
  }[progress.phase] ?? 'Processing'

  const statusLabel = (() => {
    switch (status) {
      case 'uploading': return 'Uploading…'
      case 'queued':    return 'Queued — waiting to start…'
      case 'processing':
        if (progress.total === 0) return 'Starting…'
        if (progress.phase === 'no_shots') return 'No shots detected in this clip…'
        return `${phaseLabel}… ${progress.frame} / ${progress.total} frames${pct !== null ? ` (${pct}%)` : ''}`
      default: return null
    }
  })()

  // ── Render ────────────────────────────────────────────────────────────
  return (
    <div className="page">
      <div className="page-header">
        <h1>Shot Feedback</h1>
        <p>
          Upload a clip or record with your camera — HoopsAI detects every shot, fits
          the arc, measures your release angle, and analyses your body mechanics.
        </p>
      </div>

      {/* Mode toggle */}
      {isIdle && (
        <div className="sf-mode-toggle">
          <button className={`sf-mode-btn ${mode === 'file'   ? 'sf-mode-btn-active' : ''}`} onClick={() => switchMode('file')}>Upload File</button>
          <button className={`sf-mode-btn ${mode === 'camera' ? 'sf-mode-btn-active' : ''}`} onClick={() => switchMode('camera')}>Use Camera</button>
        </div>
      )}

      {/* File drop zone */}
      {mode === 'file' && isIdle && (
        <div
          className="placeholder-zone"
          onDrop={handleDrop} onDragOver={(e) => e.preventDefault()}
          onClick={() => inputRef.current?.click()} style={{ cursor: 'pointer' }}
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
              <p style={{ marginTop: '0.4rem', fontSize: '0.8rem' }}>MP4, MOV, AVI, WebM — can contain multiple shots</p>
            </>
          )}
          <input ref={inputRef} type="file" accept="video/*" style={{ display: 'none' }} onChange={handleChange} />
        </div>
      )}

      {/* Camera mode */}
      {mode === 'camera' && isIdle && (
        <div className="sf-camera-container">
          {cameraDevices.length > 1 && (
            <select className="sf-device-select" value={selectedDeviceId}
              onChange={(e) => handleDeviceChange(e.target.value)} disabled={isRecording}>
              {cameraDevices.map(d => (
                <option key={d.deviceId} value={d.deviceId}>
                  {d.label || `Camera ${cameraDevices.indexOf(d) + 1}`}
                </option>
              ))}
            </select>
          )}
          <div className={`sf-preview-wrap ${isRecording ? 'sf-recording-active' : ''}`}>
            <video ref={previewRef} autoPlay muted playsInline className="sf-preview" />
            {isRecording && (
              <div className="sf-rec-badge">
                <span className="sf-rec-dot" />
                REC {fmtDuration(recordingDuration)}
              </div>
            )}
          </div>
          {cameraError && <p style={{ color: '#f87171', fontSize: '0.85rem' }}>{cameraError}</p>}
          <div style={{ display: 'flex', gap: '0.75rem' }}>
            {!isRecording
              ? <button className="btn btn-primary sf-rec-btn" onClick={startRecording} disabled={!stream || !!cameraError}>Start Recording</button>
              : <button className="btn btn-primary sf-stop-btn" onClick={stopRecording}>Stop &amp; Analyse</button>
            }
          </div>
        </div>
      )}

      {/* Progress bar */}
      {isRunning && (
        <div>
          <p style={{ marginBottom: '0.4rem', fontSize: '0.85rem', color: 'var(--text-muted)' }}>{statusLabel}</p>
          <div style={{ height: 10, background: 'var(--surface, #2d2d4e)', borderRadius: 999, overflow: 'hidden' }}>
            {pct !== null ? (
              <div style={{ height: '100%', width: `${pct}%`, background: 'linear-gradient(90deg, #f97316, #a855f7)', borderRadius: 999, transition: 'width 0.4s ease' }} />
            ) : (
              <div style={{ height: '100%', width: '35%', background: 'linear-gradient(90deg, #f97316, #a855f7)', borderRadius: 999, animation: 'hoops-slide 1.3s ease-in-out infinite' }} />
            )}
          </div>
        </div>
      )}

      {/* Results */}
      {isDone && (
        <div className="sf-results-stack">
          {/* Annotated video — always shown when processing is done */}
          <div className="sf-video-full-wrap">
            <p style={{ color: '#4ade80', marginBottom: '0.75rem', fontSize: '0.875rem' }}>
              Analysis complete — {shots.length} shot{shots.length !== 1 ? 's' : ''} detected
            </p>
            <video src={streamUrl} controls className="sf-video-full" />
            {downloadUrl && (
              <a href={downloadUrl} download="shot_analysis.mp4" className="btn btn-secondary"
                 style={{ textDecoration: 'none', display: 'inline-block', marginTop: '0.75rem' }}>
                Download Annotated Clip
              </a>
            )}
          </div>

          {/* No shots message */}
          {shots.length === 0 && (
            <p style={{ color: '#94a3b8' }}>
              No shots detected in this clip. The video above shows all bounding boxes the model did detect — check if the ball and player are visible.
            </p>
          )}

          {/* Summary + per-shot cards — only when shots were detected */}
          {shots.length > 0 && summary && <SummaryCard summary={summary} />}

          {shots.length > 0 && (
            <div className="sf-shots-grid">
              {shots.map((shot) => (
                <div key={shot.shot_index} className="sf-shot-item">
                  <div className="sf-shot-header">
                    <span className="sf-shot-pill">Shot {shot.shot_index}</span>
                    <span className="sf-shot-frames">frames {shot.frame_start}–{shot.frame_end}</span>
                  </div>
                  <StatsPanel stats={shot} />
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Error */}
      {error && <p style={{ color: '#f87171' }}>{error}</p>}

      {/* Action buttons */}
      <div style={{ display: 'flex', gap: '0.75rem' }}>
        {mode === 'file' && isIdle && (
          <>
            <button className="btn btn-primary" disabled={!file} onClick={handleAnalyse}>Analyse Shot</button>
            {file && <button className="btn btn-secondary" onClick={handleClear}>Clear</button>}
          </>
        )}
        {(isDone || status === 'error') && (
          <button className="btn btn-secondary" onClick={handleClear}>Analyse Another</button>
        )}
      </div>

      <div className="card">
        <h2>How it works</h2>
        <p>
          HoopsAI detects the ball in every frame, segments the trajectory into individual
          shots (using temporal gaps in ball visibility), and fits a separate parabolic arc
          per shot. The ideal release angle is <strong>45–55°</strong>. Pose analysis then
          checks elbow angle and follow-through on the release frame of each shot.
        </p>
      </div>
    </div>
  )
}
