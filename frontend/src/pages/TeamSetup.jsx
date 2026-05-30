import { useEffect, useMemo, useRef, useState } from 'react'
import client from '../api/client'
import './TeamSetup.css'

// Cycle: null → A → B → skip → null. Tap a player to cycle; long-press / right-click
// opens the dropdown for explicit choice (and mobile-friendly).
const NEXT = { '': 'A', A: 'B', B: 'skip', skip: '' }

const LABEL = {
  '': 'Tap to assign',
  A:    'Team A',
  B:    'Team B',
  skip: 'Skip',
}

/**
 * TeamSetup
 *   props.jobId             — the awaiting_seeds job
 *   props.onSubmit(payload) — fires after a successful POST to /seed-teams
 *   props.onCancel()        — user backed out
 */
export default function TeamSetup({ jobId, onSubmit, onCancel }) {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [submitting, setSubmitting] = useState(false)
  // {track_id (str): "" | "A" | "B" | "skip"}
  const [assignments, setAssignments] = useState({})
  const imageRef = useRef(null)
  const [renderSize, setRenderSize] = useState({ w: 0, h: 0 })

  useEffect(() => {
    if (!jobId) return
    let cancelled = false
    ;(async () => {
      try {
        const res = await client.get(`/video/seed-frame/${jobId}`)
        if (cancelled) return
        setData(res.data)
        const initial = {}
        for (const p of res.data.players || []) initial[String(p.track_id)] = ''
        setAssignments(initial)
      } catch (err) {
        if (cancelled) return
        setError(err?.response?.data?.detail || 'Could not load seed frame.')
      }
    })()
    return () => { cancelled = true }
  }, [jobId])

  // Track the rendered image dimensions so the overlay bboxes scale exactly.
  useEffect(() => {
    if (!imageRef.current) return
    const obs = new ResizeObserver(() => {
      const el = imageRef.current
      if (el) setRenderSize({ w: el.clientWidth, h: el.clientHeight })
    })
    obs.observe(imageRef.current)
    return () => obs.disconnect()
  }, [data?.image_b64])

  const counts = useMemo(() => {
    const c = { A: 0, B: 0, skip: 0, '': 0 }
    for (const v of Object.values(assignments)) c[v] = (c[v] || 0) + 1
    return c
  }, [assignments])

  const canSubmit = counts.A > 0 && counts.B > 0 && !submitting

  const cyclePlayer = (tid) => {
    setAssignments(a => ({ ...a, [String(tid)]: NEXT[a[String(tid)] || ''] }))
  }

  const setPlayer = (tid, val) => {
    setAssignments(a => ({ ...a, [String(tid)]: val }))
  }

  const submit = async () => {
    if (!canSubmit) return
    setSubmitting(true)
    setError(null)
    // The backend wants null for "skip"
    const payload = {}
    for (const [tid, v] of Object.entries(assignments)) {
      payload[tid] = (v === 'A' || v === 'B') ? v : null
    }
    try {
      await client.post(`/video/seed-teams/${jobId}`, { assignments: payload })
      onSubmit?.(payload)
    } catch (err) {
      setError(err?.response?.data?.detail || 'Could not start processing.')
      setSubmitting(false)
    }
  }

  if (error && !data) {
    return (
      <div className="ts-root">
        <p className="ts-error">{error}</p>
        <button className="btn btn-secondary" onClick={onCancel}>Back</button>
      </div>
    )
  }

  if (!data) {
    return (
      <div className="ts-root">
        <p className="ts-loading">Loading seed frame…</p>
      </div>
    )
  }

  const players = data.players || []
  // Scale factor from original-frame coords to rendered <img> coords
  const sx = renderSize.w / (data.width || 1)
  const sy = renderSize.h / (data.height || 1)

  return (
    <div className="ts-root">
      <header className="ts-header">
        <h2>Assign Players to Teams</h2>
        <p className="ts-sub">
          {data.game_type ? `${data.game_type} mode · ` : ''}
          Tap each visible player to cycle Team A → Team B → Skip.
          You need at least one player on each team.
        </p>
        <div className="ts-counts">
          <span className="ts-count ts-count-A">Team A · {counts.A}</span>
          <span className="ts-count ts-count-B">Team B · {counts.B}</span>
          <span className="ts-count ts-count-skip">Skipped · {counts.skip}</span>
          <span className="ts-count ts-count-pending">Unassigned · {counts[''] || 0}</span>
        </div>
      </header>

      <div className="ts-frame-wrap">
        <img
          ref={imageRef}
          src={`data:image/jpeg;base64,${data.image_b64}`}
          alt="Seed frame"
          className="ts-frame"
          draggable={false}
        />
        {players.map(p => {
          const cur = assignments[String(p.track_id)] || ''
          const [x1, y1, x2, y2] = p.bbox
          const left   = x1 * sx
          const top    = y1 * sy
          const width  = (x2 - x1) * sx
          const height = (y2 - y1) * sy
          return (
            <button
              key={p.track_id}
              type="button"
              className={`ts-bbox ts-bbox-${cur || 'pending'}`}
              style={{ left, top, width, height }}
              onClick={() => cyclePlayer(p.track_id)}
              aria-label={`Player ${p.track_id}, current: ${LABEL[cur]}`}
            >
              <span className="ts-bbox-label">
                {cur === 'A' && 'Team A'}
                {cur === 'B' && 'Team B'}
                {cur === 'skip' && 'Skip'}
                {!cur && `#${p.track_id}`}
              </span>
            </button>
          )
        })}
      </div>

      {/* Mobile-friendly list of explicit dropdowns. Always shown — gives users
          who don't want to tap bboxes a deterministic input. */}
      <div className="ts-list">
        {players.map(p => {
          const cur = assignments[String(p.track_id)] || ''
          return (
            <div key={p.track_id} className="ts-list-row">
              <span className="ts-list-tag">#{p.track_id}</span>
              <select
                value={cur}
                onChange={(e) => setPlayer(p.track_id, e.target.value)}
                className={`ts-select ts-select-${cur || 'pending'}`}
              >
                <option value="">Unassigned</option>
                <option value="A">Team A</option>
                <option value="B">Team B</option>
                <option value="skip">Skip</option>
              </select>
            </div>
          )
        })}
        {players.length === 0 && (
          <p className="ts-empty">No players detected in the seed frame — try a clearer video.</p>
        )}
      </div>

      {error && <p className="ts-error">{error}</p>}

      <div className="ts-actions">
        <button
          type="button"
          className="btn btn-primary"
          disabled={!canSubmit}
          onClick={submit}
        >
          {submitting ? 'Starting…' : 'Start Game Analysis'}
        </button>
        <button type="button" className="btn btn-secondary" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </div>
  )
}
