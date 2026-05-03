import { useState } from 'react'
import VideoSettings, { defaultVideoSettings } from '../components/VideoSettings'

export default function LiveView() {
  const [streaming, setStreaming] = useState(false)
  const [settings, setSettings] = useState(defaultVideoSettings)

  return (
    <div className="page">
      <div className="page-header">
        <h1>Live View</h1>
        <p>Stream your webcam or connected camera for real-time basketball tracking and analysis.</p>
      </div>

      <div className="placeholder-zone" style={{ minHeight: '340px', justifyContent: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
        <span className="icon">📷</span>
        {streaming ? (
          <p style={{ color: 'var(--orange)', fontWeight: 600 }}>
            Camera stream will appear here
          </p>
        ) : (
          <p>Camera feed will be displayed here once the stream starts</p>
        )}
      </div>

      <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center' }}>
        <button
          className={`btn ${streaming ? 'btn-secondary' : 'btn-primary'}`}
          onClick={() => setStreaming((s) => !s)}
        >
          {streaming ? '⏹ Stop Stream' : '▶ Start Stream'}
        </button>
        {streaming && <span className="badge badge-green">● Live</span>}
      </div>

      {/* Settings panel — always visible so user can configure before starting */}
      <VideoSettings settings={settings} onChange={setSettings} />

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
        <div className="card">
          <h2>Real-time Detection</h2>
          <p>
            Player positions, jersey numbers, and ball trajectory will be overlaid on the live
            feed using the onboard YOLO model.
          </p>
        </div>
        <div className="card">
          <h2>Live Stats</h2>
          <p>
            Shot attempts, possession time, and movement heatmaps update in real time as the
            game or drill unfolds.
          </p>
        </div>
      </div>
    </div>
  )
}
