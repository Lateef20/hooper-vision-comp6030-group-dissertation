import { useEffect, useRef, useState } from 'react'
import client, { waitForServer } from '../api/client'
import VideoSettings, { defaultVideoSettings } from '../components/VideoSettings'
import TeamScorePanel from '../components/TeamScorePanel'
import GameTimeline from '../components/GameTimeline'
import TeamSetup from './TeamSetup'
import { fmtDuration } from '../components/ShotPieces'
import './Upload.css'

const POLL_INTERVAL_MS = 1000

export default function Upload() {
  const [file, setFile] = useState(null)
  const [jobId, setJobId] = useState(null)
  const [progress, setProgress] = useState({ status: null, frame: 0, total: 0 })
  const [streamUrl, setStreamUrl] = useState(null)
  const [downloadUrl, setDownloadUrl] = useState(null)
  const [error, setError] = useState(null)
  const [settings, setSettings] = useState(defaultVideoSettings)
  const [teamMode, setTeamMode] = useState(false)
  const [gameType, setGameType] = useState('3v3')
  const [travelDetection, setTravelDetection] = useState(false)
  const [elapsedSeconds, setElapsedSeconds] = useState(0)

  const [mode, setMode] = useState('file')
  const [cameraDevices,     setCameraDevices]     = useState([])
  const [selectedDeviceId,  setSelectedDeviceId]  = useState('')
  const [stream,            setStream]            = useState(null)
  const [isRecording,       setIsRecording]       = useState(false)
  const [recordingDuration, setRecordingDuration] = useState(0)
  const [cameraError,       setCameraError]       = useState(null)
  const [capturedFile,      setCapturedFile]      = useState(null)

  const inputRef            = useRef(null)
  const pollRef             = useRef(null)
  const videoRef            = useRef(null)
  const processingStartRef  = useRef(null)
  const previewRef          = useRef(null)
  const streamRef           = useRef(null)
  const mediaRecorderRef    = useRef(null)
  const chunksRef           = useRef([])
  const durationTimerRef    = useRef(null)
  const captureRef          = useRef(null)

  const isMobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent) || navigator.maxTouchPoints > 1

  // ── Polling ───────────────────────────────────────────────────────────────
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
              gameType: teamMode ? gameType : null,

              travelDetection: !!data.travel_detection,
              settings: { ...settings },
            })
            localStorage.setItem('hv_sessions', JSON.stringify(sessions.slice(0, 20)))
          } catch { /* ignore */ }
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

  // ── Elapsed timer ─────────────────────────────────────────────────────────
  useEffect(() => {
    if (progress.status !== 'processing') return
    if (!processingStartRef.current) processingStartRef.current = Date.now()
    const timer = setInterval(() => {
      setElapsedSeconds(Math.round((Date.now() - processingStartRef.current) / 1000))
    }, 1000)
    return () => clearInterval(timer)
  }, [progress.status])

  // ── Camera ────────────────────────────────────────────────────────────────
  useEffect(() => { streamRef.current = stream }, [stream])

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach(t => t.stop())
      clearInterval(durationTimerRef.current)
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

  const handleDeviceChange = async (deviceId) => {
    setSelectedDeviceId(deviceId)
    streamRef.current?.getTracks().forEach(t => t.stop())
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
      const f = new File([blob], `game_camera${ext}`, { type: mimeType })
      setFile(f)
      handleAnalyse(f)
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

  // ── Handlers ──────────────────────────────────────────────────────────────
  const handleDrop = (e) => {
    e.preventDefault()
    const dropped = e.dataTransfer.files[0]
    if (dropped?.type.startsWith('video/')) setFile(dropped)
  }

  const handleChange = (e) => {
    const selected = e.target.files[0]
    if (selected) setFile(selected)
  }

  const handleReset = () => {
    clearInterval(pollRef.current)
    if (inputRef.current) inputRef.current.value = ''
    streamRef.current?.getTracks().forEach(t => t.stop())
    setStream(null); setCameraDevices([]); setSelectedDeviceId(''); setMode('file')
    setIsRecording(false); setRecordingDuration(0); setCameraError(null)
    setFile(null)
    setJobId(null)
    setProgress({ status: null, frame: 0, total: 0 })
    setDownloadUrl(null)
    setStreamUrl(null)
    setError(null)
    setElapsedSeconds(0)
    setTravelDetection(false)
    processingStartRef.current = null
  }

  const handleCancel = async () => {
    clearInterval(pollRef.current)
    try {
      if (jobId) await client.delete(`/video/cancel/${jobId}`)
    } catch { /* ignore */ }
    setJobId(null)
    setProgress({ status: null, frame: 0, total: 0 })
    setError(null)
  }

  const handleAnalyse = async (uploadFile = file) => {
    if (!uploadFile) return
    setError(null)
    setDownloadUrl(null)
    setProgress({ status: 'waiting_for_server', frame: 0, total: 0 })
    await waitForServer()
    setProgress({ status: 'uploading', frame: 0, total: 0 })

    const form = new FormData()
    form.append('file', uploadFile)
    form.append('settings', JSON.stringify(settings))
    form.append('team_mode', teamMode ? 'true' : 'false')
    if (teamMode) {
      form.append('game_type', gameType)
    }
    form.append('travel_detection_enabled', travelDetection ? 'true' : 'false')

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

  const seekVideo = (t) => {
    if (videoRef.current) {
      videoRef.current.scrollIntoView({ behavior: 'smooth', block: 'center' })
      videoRef.current.currentTime = t
    }
  }

  // ── Derived state ─────────────────────────────────────────────────────────
  const isIdle      = !progress.status || progress.status === null
  const isRunning   = ['waiting_for_server', 'uploading', 'queued', 'processing', 'scanning'].includes(progress.status)
  const isAwaiting  = progress.status === 'awaiting_seeds'
  const isDone      = progress.status === 'done'
  const isError     = progress.status === 'error'

  const pct = progress.total > 0
    ? Math.round((progress.frame / progress.total) * 100)
    : null

  const statusLabel = (() => {
    switch (progress.status) {
      case 'waiting_for_server': return 'Server starting up — please wait…'
      case 'uploading':    return 'Uploading…'
      case 'queued':       return 'Queued — waiting to start…'
      case 'scanning':     return pct !== null ? `Scanning players… ${pct}%` : 'Scanning players for team setup…'
      case 'processing':   return pct !== null
        ? `Processing… ${progress.frame} / ${progress.total} frames (${pct}%)${elapsedSeconds > 0 ? ` · ${elapsedSeconds}s elapsed` : ''}`
        : 'Processing…'
      case 'done':  return 'Done!'
      case 'error': return 'Error'
      default:      return null
    }
  })()

  const duration = progress.total && progress.video_fps
    ? progress.total / progress.video_fps
    : 0

  // ── Awaiting seeds ────────────────────────────────────────────────────────
  if (isAwaiting && jobId) {
    return (
      <div className="page">
        <TeamSetup
          jobId={jobId}
          onSubmit={() => setProgress(p => ({ ...p, status: 'processing' }))}
          onCancel={handleCancel}
        />
      </div>
    )
  }

  // ── Main render ───────────────────────────────────────────────────────────
  return (
    <div className="page">
      <div className="page-header">
        <h1>Upload Video</h1>
        <p>Upload a pre-recorded basketball game or training clip for AI-powered analysis.</p>
      </div>

      {/* ── Mode toggle — only when idle ── */}
      {isIdle && (
        <div className="sf-mode-toggle">
          <button className={`sf-mode-btn ${mode === 'file'   ? 'sf-mode-btn-active' : ''}`} onClick={() => switchMode('file')}>Upload File</button>
          <button className={`sf-mode-btn ${mode === 'camera' ? 'sf-mode-btn-active' : ''}`} onClick={() => switchMode('camera')}>Use Camera</button>
        </div>
      )}

      {/* ── File drop zone ── */}
      {mode === 'file' && !isDone && !isError && (
        <div
          className="placeholder-zone"
          onDrop={!isRunning ? handleDrop : undefined}
          onDragOver={(e) => e.preventDefault()}
          onClick={!isRunning ? () => inputRef.current?.click() : undefined}
          style={{ cursor: isRunning ? 'default' : 'pointer', opacity: isRunning ? 0.5 : 1 }}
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
              if (f) { setFile(f); setCapturedFile(f) }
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
              <p>Tap to record a clip with your camera</p>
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
                <button className="btn btn-secondary" onClick={() => { setCapturedFile(null); setFile(null); captureRef.current?.click() }}>
                  Retake
                </button>
                <button className="btn btn-primary" onClick={() => handleAnalyse(capturedFile)}>
                  Analyse Video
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

      {/* ── Settings — only before run ── */}
      {isIdle && (
        <VideoSettings
          settings={settings}
          onChange={setSettings}
          teamMode={teamMode}
          onTeamModeChange={setTeamMode}
          gameType={gameType}
          onGameTypeChange={setGameType}
          travelDetection={travelDetection}
          onTravelDetectionChange={setTravelDetection}
        />
      )}

      {/* ── Progress bar ── */}
      {isRunning && (
        <div>
          <p style={{ marginBottom: '0.4rem', fontSize: '0.85rem', color: 'var(--text-muted)' }}>
            {statusLabel}
          </p>
          <div style={{ height: 10, background: 'var(--surface, #2d2d4e)', borderRadius: 999, overflow: 'hidden' }}>
            {pct !== null ? (
              <div style={{
                height: '100%', width: `${pct}%`,
                background: 'linear-gradient(90deg, #4f8ef7, #a855f7)',
                borderRadius: 999, transition: 'width 0.4s ease',
              }} />
            ) : (
              <div style={{
                height: '100%', width: '35%',
                background: 'linear-gradient(90deg, #4f8ef7, #a855f7)',
                borderRadius: 999, animation: 'hoops-slide 1.3s ease-in-out infinite',
              }} />
            )}
          </div>
        </div>
      )}

      {/* ── Results ── */}
      {isDone && streamUrl && (
        <div>
          <div style={{ display: 'flex', gap: '0.5rem', flexWrap: 'wrap', marginBottom: '0.75rem', alignItems: 'center' }}>
            <p style={{ color: '#4ade80', margin: 0, fontWeight: 600 }}>Processing complete!</p>
            {progress.processing_duration_seconds != null && (
              <span className="upload-chip upload-chip-blue">{progress.processing_duration_seconds}s</span>
            )}
            {progress.total > 0 && (
              <span className="upload-chip upload-chip-purple">{progress.total} frames</span>
            )}
            {progress.throughput_fps != null && (
              <span className="upload-chip upload-chip-green">{progress.throughput_fps} fps</span>
            )}
          </div>

          <video
            ref={videoRef}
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


          {progress.team_mode && progress.team_final_score && (
            <>
              <TeamScorePanel
                score={progress.team_final_score}
                stats={progress.team_stats}
                shotLog={progress.team_shot_log ?? []}
                onSeek={seekVideo}
                timeline={
                  <GameTimeline
                    shotLog={progress.team_shot_log ?? []}
                    duration={duration}
                    onSeek={seekVideo}
                  />
                }
              />
            </>
          )}
        </div>
      )}

      {/* ── Error ── */}
      {isError && (
        <p style={{ color: '#f87171' }}>{error}</p>
      )}

      {/* ── Action buttons ── */}
      <div style={{ display: 'flex', gap: '0.75rem', marginTop: '0.5rem' }}>
        {isIdle && mode === 'file' && (
          <>
            <button className="btn btn-primary" disabled={!file} onClick={() => handleAnalyse()}>
              Analyse Video
            </button>
            {file && (
              <button className="btn btn-secondary" onClick={handleReset}>
                Clear
              </button>
            )}
          </>
        )}

        {isRunning && (
          <button className="btn btn-secondary" onClick={handleCancel}>
            Cancel
          </button>
        )}

        {(isDone || isError) && (
          <button className="btn btn-secondary" onClick={handleReset}>
            Upload Another
          </button>
        )}

        {isDone && downloadUrl && (
          <a
            href={downloadUrl}
            download="annotated_output.mp4"
            className="btn btn-primary"
            style={{ textDecoration: 'none' }}
          >
            Download Video
          </a>
        )}
      </div>

      {/* ── Info card — only when idle ── */}
      {isIdle && (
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
      )}
    </div>
  )
}
