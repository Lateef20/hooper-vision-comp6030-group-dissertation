import { useEffect, useRef, useState } from 'react'
import client, { waitForServer } from '../api/client'
import {
  fmtDuration,
  ShotBlock,
  ShotPagination,
  SummaryCard,
} from '../components/ShotPieces'
import './ShotFeedback.css'

const POLL_INTERVAL_MS = 1500

function saveToShotHistory(jobId, filename, expiresAt, summary) {
  try {
    const sessions = JSON.parse(localStorage.getItem('hv_shot_sessions') || '[]')
    if (sessions.some(s => s.jobId === jobId)) return
    sessions.unshift({
      jobId,
      filename: filename || 'shot_video',
      timestamp: new Date().toISOString(),
      expiresAt: expiresAt || null,
      type: 'shot',
      summary: summary || null,
    })
    localStorage.setItem('hv_shot_sessions', JSON.stringify(sessions.slice(0, 20)))
  } catch { /* ignore storage errors */ }
}

// ── Main page ─────────────────────────────────────────────────────────────────
export default function ShotFeedback() {
  const [jobId,       setJobId]       = useState(null)
  const [status,      setStatus]      = useState(null)
  const [progress,    setProgress]    = useState({ frame: 0, total: 0, phase: 'scanning' })
  const [shots,       setShots]       = useState([])
  const [summary,     setSummary]     = useState(null)
  const [streamUrl,   setStreamUrl]   = useState(null)
  const [downloadUrl, setDownloadUrl] = useState(null)
  const [error,       setError]       = useState(null)
  const [currentShotIndex, setCurrentShotIndex] = useState(0)

  const applyResult = (id, data) => {
    setShots(data.shots || [])
    setSummary(data.summary || null)
    setStreamUrl(`${client.defaults.baseURL}/shot/stream/${id}`)
    setDownloadUrl(`${client.defaults.baseURL}/shot/result/${id}`)
    setStatus('done')
  }

  useEffect(() => {
    const saved = sessionStorage.getItem('shot_job_id')
    if (!saved) return
    client.get(`/shot/progress/${saved}`).then(({ data }) => {
      if (data.status === 'done') {
        setJobId(saved)
        applyResult(saved, data)
        saveToShotHistory(saved, data.filename, data.expires_at, data.summary)
      } else if (['queued', 'processing'].includes(data.status)) {
        setJobId(saved)
        setProgress({ frame: data.frame ?? 0, total: data.total ?? 0, phase: data.phase ?? 'scanning' })
      } else {
        sessionStorage.removeItem('shot_job_id')
      }
    }).catch(() => sessionStorage.removeItem('shot_job_id'))
  }, [])

  const [mode, setMode] = useState('file')
  const [file, setFile] = useState(null)

  const [cameraDevices,     setCameraDevices]     = useState([])
  const [selectedDeviceId,  setSelectedDeviceId]  = useState('')
  const [stream,            setStream]            = useState(null)
  const [isRecording,       setIsRecording]       = useState(false)
  const [recordingDuration, setRecordingDuration] = useState(0)
  const [cameraError,       setCameraError]       = useState(null)
  const [capturedFile,      setCapturedFile]      = useState(null)

  const previewRef          = useRef(null)
  const streamRef           = useRef(null)
  const mediaRecorderRef    = useRef(null)
  const chunksRef           = useRef([])
  const durationTimerRef    = useRef(null)
  const inputRef            = useRef(null)
  const captureRef          = useRef(null)
  const pollRef             = useRef(null)
  const videoRef            = useRef(null)
  const uploadedFilenameRef = useRef(null)

  const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent) || navigator.maxTouchPoints > 1

  useEffect(() => { streamRef.current = stream }, [stream])

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach(t => t.stop())
      clearInterval(durationTimerRef.current)
      clearInterval(pollRef.current)
    }
  }, [])

  useEffect(() => {
    if (mode !== 'camera') return
    if (isMobile) return
    let cancelled = false
    const init = async () => {
      setCameraError(null)
      if (!navigator.mediaDevices?.getUserMedia) {
        setCameraError('Camera API not available. Open the app on localhost or over HTTPS.')
        return
      }
      try {
        const s = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1080 } },
          audio: false,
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
        if (!cancelled) setCameraError(err.name === 'NotAllowedError' ? 'Camera permission denied by the browser.' : 'Could not access camera: ' + err.message)
      }
    }
    init()
    return () => { cancelled = true }
  }, [mode])

  useEffect(() => {
    if (previewRef.current && stream) previewRef.current.srcObject = stream
  }, [stream])

  useEffect(() => {
    if (!jobId) return
    pollRef.current = setInterval(async () => {
      try {
        const { data } = await client.get(`/shot/progress/${jobId}`)
        setStatus(data.status)
        setProgress({ frame: data.frame ?? 0, total: data.total ?? 0, phase: data.phase ?? 'scanning' })
        if (data.status === 'done') {
          clearInterval(pollRef.current)
          applyResult(jobId, data)
          saveToShotHistory(jobId, uploadedFilenameRef.current || data.filename, data.expires_at, data.summary)
        } else if (data.status === 'error') {
          clearInterval(pollRef.current)
          setError(data.error || 'Analysis failed on the server.')
        } else if (data.status === 'cancelled') {
          clearInterval(pollRef.current)
          sessionStorage.removeItem('shot_job_id')
        }
      } catch {
        clearInterval(pollRef.current)
        setError('Lost contact with the server.')
      }
    }, POLL_INTERVAL_MS)
    return () => clearInterval(pollRef.current)
  }, [jobId])

  // Reset the paginated viewer whenever a new job's shots come in.
  useEffect(() => { setCurrentShotIndex(0) }, [jobId])

  // ← / → keyboard navigation between shots, only when a finished session is on screen.
  useEffect(() => {
    if (status !== 'done' || shots.length <= 1) return
    const onKey = (e) => {
      const tag = e.target?.tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return
      if (e.key === 'ArrowLeft')  { setCurrentShotIndex(i => Math.max(0, i - 1)) }
      if (e.key === 'ArrowRight') { setCurrentShotIndex(i => Math.min(shots.length - 1, i + 1)) }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [status, shots.length])

  useEffect(() => {
    if (!jobId || !['queued', 'processing'].includes(status)) return
    const onVisible = () => {
      if (document.hidden) return
      client.get(`/shot/progress/${jobId}`).then(({ data }) => {
        setStatus(data.status)
        setProgress({ frame: data.frame ?? 0, total: data.total ?? 0, phase: data.phase ?? 'scanning' })
        if (data.status === 'done') {
          clearInterval(pollRef.current)
          applyResult(jobId, data)
        }
      }).catch(() => { clearInterval(pollRef.current); setError('Lost contact with the server.') })
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => document.removeEventListener('visibilitychange', onVisible)
  }, [jobId, status])

  const uploadAndAnalyse = async (uploadFile) => {
    uploadedFilenameRef.current = uploadFile.name
    setError(null); setShots([]); setSummary(null); setStreamUrl(null)
    setStatus('waiting_for_server')
    await waitForServer()
    setStatus('uploading')
    const form = new FormData()
    form.append('file', uploadFile)
    try {
      const { data } = await client.post('/shot/upload', form, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      sessionStorage.setItem('shot_job_id', data.job_id)
      setJobId(data.job_id)
    } catch (err) {
      setError(err?.response?.data?.detail || 'Upload failed.')
      setStatus(null)
    }
  }

  const handleDrop    = (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f?.type.startsWith('video/')) setFile(f) }
  const handleChange  = (e) => { if (e.target.files[0]) setFile(e.target.files[0]) }
  const handleAnalyse = ()  => { if (file) uploadAndAnalyse(file) }

  const handleDeviceChange = async (deviceId) => {
    setSelectedDeviceId(deviceId)
    streamRef.current?.getTracks().forEach(t => t.stop())
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError('Camera API not available. Open the app on localhost or over HTTPS.')
      return
    }
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        video: { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      })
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

  const switchMode = (newMode) => {
    if (newMode === mode) return
    if (isRecording) { clearInterval(durationTimerRef.current); mediaRecorderRef.current?.stop(); setIsRecording(false) }
    if (newMode === 'file') { streamRef.current?.getTracks().forEach(t => t.stop()); setStream(null); setCameraDevices([]); setSelectedDeviceId(''); setCapturedFile(null) }
    setMode(newMode); setRecordingDuration(0); setCameraError(null)
  }

  const handleClear = () => {
    sessionStorage.removeItem('shot_job_id')
    clearInterval(pollRef.current)
    setFile(null); setJobId(null); setStatus(null)
    setProgress({ frame: 0, total: 0, phase: 'scanning' })
    setShots([]); setSummary(null); setStreamUrl(null); setDownloadUrl(null)
    setError(null); setCameraError(null)
  }

  const handleCancel = async () => {
    if (!jobId) return
    try {
      await client.delete(`/shot/cancel/${jobId}`)
    } catch { /* server-side already gone — reset UI regardless */ }
    handleClear()
  }

  const handleJump = (seconds) => {
    const v = videoRef.current
    if (!v) return
    // Scroll first (animation runs async), then seek + pause synchronously.
    // No autoplay — user needs time to inspect the frame at their own pace.
    window.scrollTo({ top: 0, behavior: 'smooth' })
    v.currentTime = seconds
    v.pause()
  }

  const isRunning = ['waiting_for_server', 'uploading', 'queued', 'processing'].includes(status)
  const isDone    = status === 'done'
  const isIdle    = !isRunning && !isDone && status !== 'error'
  const pct = progress.total > 0 ? Math.round((progress.frame / progress.total) * 100) : null
  const phaseLabel = {
    scanning:   'Scanning',
    pose:       'Pose analysis',
    computing:  'Computing metrics',
    extracting: 'Extracting frames',
    annotating: 'Annotating',
    no_shots:   'No shots detected',
  }[progress.phase] ?? 'Processing'
  const statusLabel = (() => {
    switch (status) {
      case 'waiting_for_server': return 'Server starting up — please wait…'
      case 'uploading': return 'Uploading…'
      case 'queued':    return 'Queued — waiting to start…'
      case 'processing':
        if (progress.total === 0) return 'Starting…'
        if (progress.phase === 'no_shots') return 'No shots detected in this clip…'
        return `${phaseLabel}… ${progress.frame} / ${progress.total} frames${pct !== null ? ` (${pct}%)` : ''}`
      default: return null
    }
  })()

  return (
    <div className="page">
      <div className="page-header">
        <h1>Shot Feedback</h1>
        <p>
          Upload a clip or record with your camera — HoopsAI detects every shot, fits
          the arc, measures release mechanics, and produces a frame-by-frame breakdown
          you can scrub through.
        </p>
      </div>

      {isIdle && (
        <div className="sf-mode-toggle">
          <button className={`sf-mode-btn ${mode === 'file'   ? 'sf-mode-btn-active' : ''}`} onClick={() => switchMode('file')}>Upload File</button>
          <button className={`sf-mode-btn ${mode === 'camera' ? 'sf-mode-btn-active' : ''}`} onClick={() => switchMode('camera')}>Use Camera</button>
        </div>
      )}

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

      {/* ── Native camera capture (mobile) ── */}
      {mode === 'camera' && isMobile && (
        <>
          <input
            ref={captureRef}
            type="file"
            accept="video/*"
            capture="environment"
            style={{ display: 'none' }}
            onChange={(e) => {
              const f = e.target.files[0]
              if (f) setCapturedFile(f)
              e.target.value = ''
            }}
          />
          {!capturedFile && isIdle && (
            <div
              className="placeholder-zone"
              onClick={() => captureRef.current?.click()}
              style={{ cursor: 'pointer' }}
            >
              <span className="icon">📷</span>
              <p>Tap to record a shot with your camera</p>
              <p style={{ marginTop: '0.4rem', fontSize: '0.8rem' }}>Your device's native camera will open</p>
              {cameraError && <p style={{ color: '#f87171', fontSize: '0.85rem', marginTop: '0.5rem' }}>{cameraError}</p>}
            </div>
          )}
          {capturedFile && isIdle && (
            <div className="sf-camera-container">
              <video
                src={URL.createObjectURL(capturedFile)}
                controls
                playsInline
                style={{ width: '100%', borderRadius: '8px', background: '#000' }}
              />
              <div style={{ display: 'flex', gap: '0.75rem' }}>
                <button className="btn btn-secondary" onClick={() => { setCapturedFile(null); captureRef.current?.click() }}>
                  Retake
                </button>
                <button className="btn btn-primary" onClick={() => uploadAndAnalyse(capturedFile)}>
                  Analyse Shot
                </button>
              </div>
            </div>
          )}
        </>
      )}

      {/* ── WebRTC preview (desktop) ── */}
      {mode === 'camera' && !isMobile && isIdle && (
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

      {isRunning && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
          <p style={{ marginBottom: 0, fontSize: '0.85rem', color: 'var(--text-muted)' }}>{statusLabel}</p>
          <div style={{ height: 10, background: 'var(--surface, #2d2d4e)', borderRadius: 999, overflow: 'hidden' }}>
            {pct !== null ? (
              <div style={{ height: '100%', width: `${pct}%`, background: 'linear-gradient(90deg, #f97316, #a855f7)', borderRadius: 999, transition: 'width 0.4s ease' }} />
            ) : (
              <div style={{ height: '100%', width: '35%', background: 'linear-gradient(90deg, #f97316, #a855f7)', borderRadius: 999, animation: 'hoops-slide 1.3s ease-in-out infinite' }} />
            )}
          </div>
          <button
            type="button"
            className="btn btn-secondary"
            onClick={handleCancel}
            style={{ alignSelf: 'flex-start', fontSize: '0.8rem', padding: '0.35rem 0.9rem' }}
          >
            Cancel
          </button>
        </div>
      )}

      {isDone && (
        <div className="sf-results-stack">
          <div className="sf-video-full-wrap">
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.75rem' }}>
              <p style={{ color: '#4ade80', fontSize: '0.875rem', margin: 0 }}>
                Analysis complete — {shots.length} shot{shots.length !== 1 ? 's' : ''} detected
              </p>
              <button className="btn btn-secondary" onClick={handleClear} style={{ fontSize: '0.8rem', padding: '0.35rem 0.75rem' }}>
                Analyse Another
              </button>
            </div>
            <video ref={videoRef} src={streamUrl} controls className="sf-video-full" />
            {downloadUrl && (
              <a href={downloadUrl} download="shot_analysis.mp4" className="btn btn-secondary"
                 style={{ textDecoration: 'none', display: 'inline-block', marginTop: '0.75rem' }}>
                Download Annotated Clip
              </a>
            )}
          </div>

          {shots.length === 0 && (
            <p style={{ color: '#94a3b8' }}>
              No shots detected in this clip. The video above shows all bounding boxes the model did detect — check if the ball and player are visible.
            </p>
          )}

          {shots.length > 0 && summary && <SummaryCard summary={summary} />}

          {shots.length > 0 && (
            <div className="sf-shots-section">
              {shots.length > 1 && (
                <ShotPagination
                  shots={shots}
                  currentIndex={Math.min(currentShotIndex, shots.length - 1)}
                  onSelect={setCurrentShotIndex}
                />
              )}
              <ShotBlock
                key={shots[Math.min(currentShotIndex, shots.length - 1)].shot_index}
                shot={shots[Math.min(currentShotIndex, shots.length - 1)]}
                onJump={handleJump}
              />
            </div>
          )}
        </div>
      )}

      {error && <p style={{ color: '#f87171' }}>{error}</p>}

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
          HoopsAI detects every ball, player, and basket in the clip; segments each shot
          by combining the Player-Shooting class with a Ball-in-Basket cooldown signal;
          runs full-frame pose estimation; then derives release mechanics, knee bend,
          drift, head stability, ball spin, and timing for every shot. Each metric is
          paired with the exact frame it was measured at — click <em>Jump</em> on any
          card to scrub the video to that moment.
        </p>
      </div>
    </div>
  )
}
