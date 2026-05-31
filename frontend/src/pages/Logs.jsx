import { useEffect, useRef, useState } from 'react'
import client from '../api/client'
import './Logs.css'

const WS_URL = client.defaults.baseURL.replace(/^http/, 'ws') + '/logs/ws'
const MAX_LINES   = 500

const LEVEL_CLS = {
  ERROR:    'log-error',
  CRITICAL: 'log-error',
  WARNING:  'log-warning',
  INFO:     'log-info',
  DEBUG:    'log-debug',
}

function levelClass(line) {
  for (const [token, cls] of Object.entries(LEVEL_CLS)) {
    if (line.includes(` ${token} `) || line.includes(` ${token}\t`)) return cls
  }
  return 'log-default'
}

export default function Logs() {
  const [lines,     setLines]     = useState([])
  const [connected, setConnected] = useState(false)
  const [paused,    setPaused]    = useState(false)
  const [filter,    setFilter]    = useState('')

  const bottomRef   = useRef(null)
  const pausedRef   = useRef(false)
  const wsRef       = useRef(null)
  const pendingRef  = useRef([])  // buffer while paused

  pausedRef.current = paused

  // Auto-scroll
  useEffect(() => {
    if (!paused) bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [lines, paused])

  // WebSocket
  useEffect(() => {
    let ws
    let retryTimer

    const connect = () => {
      ws = new WebSocket(WS_URL)
      wsRef.current = ws

      ws.onopen  = () => setConnected(true)
      ws.onclose = () => {
        setConnected(false)
        retryTimer = setTimeout(connect, 3000)
      }
      ws.onerror = () => ws.close()

      ws.onmessage = (e) => {
        const line = e.data
        if (pausedRef.current) {
          pendingRef.current.push(line)
          return
        }
        setLines(prev => {
          const next = [...prev, line]
          return next.length > MAX_LINES ? next.slice(-MAX_LINES) : next
        })
      }
    }

    connect()
    return () => {
      clearTimeout(retryTimer)
      ws?.close()
    }
  }, [])

  const handlePauseToggle = () => {
    if (paused) {
      // Flush buffered lines
      const pending = pendingRef.current
      pendingRef.current = []
      setLines(prev => {
        const next = [...prev, ...pending]
        return next.length > MAX_LINES ? next.slice(-MAX_LINES) : next
      })
    }
    setPaused(p => !p)
  }

  const handleClear = () => {
    setLines([])
    pendingRef.current = []
  }

  const visible = filter
    ? lines.filter(l => l.toLowerCase().includes(filter.toLowerCase()))
    : lines

  return (
    <div className="page">
      <div className="page-header">
        <h1>Backend Logs</h1>
        <p>Real-time log stream from the Python backend.</p>
      </div>

      {/* Toolbar */}
      <div className="log-toolbar">
        <span className={`log-status ${connected ? 'log-status-on' : 'log-status-off'}`}>
          <span className="log-status-dot" />
          {connected ? 'Connected' : 'Reconnecting…'}
        </span>

        <input
          className="log-filter"
          placeholder="Filter…"
          value={filter}
          onChange={e => setFilter(e.target.value)}
        />

        <button className="btn btn-secondary log-btn" onClick={handlePauseToggle}>
          {paused ? `Resume (${pendingRef.current.length} pending)` : 'Pause'}
        </button>
        <button className="btn btn-secondary log-btn" onClick={handleClear}>
          Clear
        </button>
      </div>

      {/* Terminal */}
      <div className="log-terminal">
        {visible.length === 0 ? (
          <span className="log-empty">
            {connected ? 'Waiting for log output…' : 'Connecting to backend…'}
          </span>
        ) : (
          visible.map((line, i) => (
            <div key={`${i}-${line}`} className={`log-line ${levelClass(line)}`}>
              {line}
            </div>
          ))
        )}
        <div ref={bottomRef} />
      </div>

      <p className="log-hint">
        Showing last {MAX_LINES} lines · logs from all backend modules
      </p>
    </div>
  )
}
