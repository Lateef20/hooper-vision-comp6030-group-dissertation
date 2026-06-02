import { useEffect, useMemo, useRef, useState } from 'react'
import client from '../api/client'
import './TeamSetup.css'

/**
 * TeamSetup — multi-frame seeding with player-ID assignment
 *
 * The user taps each bbox and cycles through player IDs (#1, #2, … #N).
 * IDs 1–ppt are Team A, (ppt+1)–(2*ppt) are Team B.
 * Because track IDs change across frames (occlusion, re-entry), assigning
 * the SAME player number to the same person in different frames ensures
 * all their track IDs are seeded with the correct team.
 *
 * Phase 2 still receives the existing {track_id: "A"|"B"|null} format.
 *
 * props.jobId             — the awaiting_seeds job
 * props.onSubmit(payload) — fires after a successful POST to /seed-teams
 * props.onCancel()        — user backed out
 */
export default function TeamSetup({ jobId, onSubmit, onCancel }) {
  const [labeledFrames, setLabeledFrames]   = useState([])
  const [activeFrameIdx, setActiveFrameIdx] = useState(null)
  const [candidates, setCandidates]         = useState([])
  const [gameType, setGameType]             = useState(null)
  const [error, setError]                   = useState(null)
  const [submitting, setSubmitting]         = useState(false)
  const [refreshing, setRefreshing]         = useState(false)
  const [loaded, setLoaded]                 = useState(false)
  const [playerCrops, setPlayerCrops]       = useState({})  // {'1': dataUrl, ...}
  const [lightbox, setLightbox]             = useState(null) // {src, playerId} | null
  const imageRef   = useRef(null)
  const [renderSize, setRenderSize] = useState({ w: 0, h: 0 })

  // ── Load initial seed frame + thumbnail candidates ──────────────────────────
  useEffect(() => {
    if (!jobId) return
    let cancelled = false
    ;(async () => {
      try {
        const res = await client.get(`/video/seed-frame/${jobId}`)
        if (cancelled) return
        const fIdx = res.data.frame_idx ?? 0
        const gt   = res.data.game_type ?? null
        const initial = {}
        for (const p of res.data.players || []) initial[String(p.track_id)] = ''
        setLabeledFrames([{ frameIdx: fIdx, data: res.data, assignments: initial }])
        setActiveFrameIdx(fIdx)
        setGameType(gt)
        setLoaded(true)

        client.get(`/video/seed-frame/${jobId}/candidates`)
          .then(r => {
            if (cancelled) return
            const list = r.data || []
            if (!list.some(c => c.frame_idx === fIdx)) {
              list.unshift({
                frame_idx:    fIdx,
                image_b64:    res.data.image_b64,
                player_count: res.data.players?.length ?? 0,
              })
            }
            setCandidates(list)
          })
          .catch(e => console.warn('candidates:', e?.response?.status))
      } catch (err) {
        if (cancelled) return
        setError(err?.response?.data?.detail || 'Could not load seed frame.')
      }
    })()
    return () => { cancelled = true }
  }, [jobId])

  // ── Derived game constants ──────────────────────────────────────────────────
  const ppt          = gameType ? parseInt(gameType[0]) : 0   // players per team
  const totalPlayers = ppt * 2

  // Cycle: '' → '1' → '2' → … → '(2*ppt)' → 'skip' → ''
  const CYCLE = useMemo(() => {
    const c = { '': totalPlayers > 0 ? '1' : 'skip', skip: '' }
    for (let i = 1; i <= totalPlayers; i++) {
      c[String(i)] = i < totalPlayers ? String(i + 1) : 'skip'
    }
    return c
  }, [totalPlayers])

  // CSS class suffix for a given assignment value
  const playerClass = (v) => {
    if (!v || v === '') return 'pending'
    if (v === 'skip') return 'skip'
    const n = parseInt(v)
    return n <= ppt ? 'A' : 'B'
  }

  // ── Resize observer for bbox overlay ───────────────────────────────────────
  const activeData = labeledFrames.find(f => f.frameIdx === activeFrameIdx)?.data || null
  useEffect(() => {
    if (!imageRef.current) return
    const obs = new ResizeObserver(() => {
      const el = imageRef.current
      if (el) setRenderSize({ w: el.clientWidth, h: el.clientHeight })
    })
    obs.observe(imageRef.current)
    return () => obs.disconnect()
  }, [activeData?.image_b64])

  // ── Merged assignments — specific player ID wins over skip/unassigned ───────
  const allAssignments = useMemo(() => {
    const priority = (v) => (!v || v === '') ? 0 : v === 'skip' ? 1 : 2
    const merged = {}
    for (const lf of labeledFrames) {
      for (const [tid, v] of Object.entries(lf.assignments)) {
        if (!(tid in merged) || priority(v) > priority(merged[tid])) {
          merged[tid] = v
        }
      }
    }
    return merged
  }, [labeledFrames])

  // Count distinct tracks per team, skip, and unassigned
  const counts = useMemo(() => {
    const c = { A: 0, B: 0, skip: 0, '': 0 }
    for (const v of Object.values(allAssignments)) {
      if (!v || v === '') { c['']++; continue }
      if (v === 'skip')  { c.skip++; continue }
      const n = parseInt(v)
      if (n <= ppt) c.A++; else c.B++
    }
    return c
  }, [allAssignments, ppt])

  // Which player IDs (e.g. '1','2','3') have at least one track assigned
  const assignedIds = useMemo(() => new Set(
    Object.values(allAssignments).filter(v => v && v !== '' && v !== 'skip')
  ), [allAssignments])

  // True when every player ID slot for this game type has been filled
  const isComplete = totalPlayers > 0 &&
    Array.from({ length: totalPlayers }, (_, i) => String(i + 1)).every(id => assignedIds.has(id))

  // Per-frame: true when every visible player bbox has a non-'' assignment
  const frameCompletion = useMemo(() => {
    const map = {}
    for (const lf of labeledFrames) {
      const vals = Object.values(lf.assignments)
      map[lf.frameIdx] = vals.length > 0 && vals.every(v => v !== '')
    }
    return map
  }, [labeledFrames])

  const canSubmit = isComplete && !submitting

  // ── Keep playerCrops in sync — clear photos for IDs with no assignments ────
  useEffect(() => {
    const usedIds = new Set(
      Object.values(allAssignments).filter(v => v && v !== '' && v !== 'skip')
    )
    setPlayerCrops(prev => {
      const next = {}
      for (const [id, crop] of Object.entries(prev)) {
        if (usedIds.has(id)) next[id] = crop
      }
      return next
    })
  }, [allAssignments])

  // ── Per-active-frame assignment helpers ────────────────────────────────────
  const activeAssignments = labeledFrames.find(f => f.frameIdx === activeFrameIdx)?.assignments || {}

  const updateAssignment = (tid, val) => {
    setLabeledFrames(frames => frames.map(f =>
      f.frameIdx === activeFrameIdx
        ? { ...f, assignments: { ...f.assignments, [String(tid)]: val } }
        : f
    ))
  }

  // Extract a crop from the current frame image and store it as the reference
  // photo for the given player ID.
  const captureCrop = (playerId, bbox) => {
    if (!activeData?.image_b64 || !playerId || playerId === 'skip') return
    if (playerCrops[playerId]) return  // already have a reference photo — don't overwrite
    const [x1, y1, x2, y2] = bbox.map(Math.round)
    const w = Math.max(1, x2 - x1)
    const h = Math.max(1, y2 - y1)
    const canvas = document.createElement('canvas')
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')
    const img = new Image()
    img.onload = () => {
      ctx.drawImage(img, x1, y1, w, h, 0, 0, w, h)
      setPlayerCrops(prev => ({ ...prev, [playerId]: canvas.toDataURL('image/jpeg', 0.8) }))
    }
    img.src = `data:image/jpeg;base64,${activeData.image_b64}`
  }

  const cyclePlayer = (p) => {
    const newVal = CYCLE[activeAssignments[String(p.track_id)] || ''] ?? ''
    updateAssignment(p.track_id, newVal)
    if (newVal && newVal !== 'skip' && newVal !== '') captureCrop(newVal, p.bbox)
  }
  const setPlayer = (p, val) => {
    updateAssignment(p.track_id, val)
    if (val && val !== 'skip' && val !== '') captureCrop(val, p.bbox)
  }

  // ── Frame removal ───────────────────────────────────────────────────────────
  const removeFrame = (frameIdx) => {
    setLabeledFrames(frames => frames.filter(f => f.frameIdx !== frameIdx))
    if (activeFrameIdx === frameIdx) {
      const remaining = labeledFrames.filter(f => f.frameIdx !== frameIdx)
      setActiveFrameIdx(remaining.length > 0 ? remaining[remaining.length - 1].frameIdx : null)
    }
  }

  // ── Frame selection ─────────────────────────────────────────────────────────
  const selectFrame = async (frameIdx) => {
    if (labeledFrames.some(f => f.frameIdx === frameIdx)) {
      setActiveFrameIdx(frameIdx)
      return
    }
    if (refreshing) return
    setRefreshing(true)
    setError(null)
    try {
      const res = await client.post(`/video/seed-frame/${jobId}/select`, { frame_idx: frameIdx })
      const initial = {}
      for (const p of res.data.players || []) initial[String(p.track_id)] = ''
      setLabeledFrames(frames => [...frames, { frameIdx, data: res.data, assignments: initial }])
      setActiveFrameIdx(frameIdx)
    } catch (err) {
      setError(err?.response?.data?.detail || 'Could not load that frame.')
    } finally {
      setRefreshing(false)
    }
  }

  // ── Submit — one seed track per player ID, A/B derived from number ────────
  const submit = async () => {
    if (!canSubmit) return
    setSubmitting(true)
    setError(null)

    // Multi-frame labeling means the same player can appear as different track
    // IDs across frames. Phase 2 treats each seeded track as a separate identity
    // anchor, so sending all of them creates more identities than actual players.
    // Pick ONE representative track per player ID (first found) so Phase 2 gets
    // exactly ppt*2 seeds — one per physical player.
    const idToTrack = {}   // {'1': 'track_id', ...}
    for (const [tid, v] of Object.entries(allAssignments)) {
      if (!v || v === '' || v === 'skip') continue
      if (!(v in idToTrack)) idToTrack[v] = tid
    }

    const payload = {}
    for (const [playerId, tid] of Object.entries(idToTrack)) {
      const n = parseInt(playerId)
      payload[tid] = n <= ppt ? 'A' : 'B'
    }
    // Explicitly skipped tracks (referees/spectators) are still useful as null seeds
    for (const [tid, v] of Object.entries(allAssignments)) {
      if (v === 'skip') payload[tid] = null
    }
    try {
      await client.post(`/video/seed-teams/${jobId}`, { assignments: payload })
      onSubmit?.(payload)
    } catch (err) {
      setError(err?.response?.data?.detail || 'Could not start processing.')
      setSubmitting(false)
    }
  }

  // ── Early returns — only before initial load ────────────────────────────────
  if (!loaded) {
    if (error) {
      return (
        <div className="ts-root">
          <p className="ts-error">{error}</p>
          <button className="btn btn-secondary" onClick={onCancel}>Back</button>
        </div>
      )
    }
    return <div className="ts-root"><p className="ts-loading">Loading seed frame…</p></div>
  }

  const players = activeData?.players || []
  const sx = renderSize.w / (activeData?.width  || 1)
  const sy = renderSize.h / (activeData?.height || 1)

  // Build dropdown options for the mobile list
  const dropdownOptions = []
  for (let i = 1; i <= totalPlayers; i++) {
    dropdownOptions.push({ value: String(i), label: `#${i} — Team ${i <= ppt ? 'A' : 'B'}` })
  }

  return (
    <div className="ts-root">
      <header className="ts-header">
        <h2>Assign Players</h2>
        <p className="ts-sub">
          {gameType ? `${gameType} mode · ` : ''}
          Tap each player and assign them a number. #1–#{ppt || '?'} are Team A, #{(ppt || 0) + 1}–#{totalPlayers || '?'} are Team B.
          Label multiple frames — the same player number in different frames links their track IDs.
        </p>

        {/* Player count for current frame */}
        {(() => {
          const required = totalPlayers
          const visible  = players.length
          const hasEnough = required === 0 || visible >= required
          return required > 0 && (
            <p className={`ts-player-count ${hasEnough ? 'ts-player-count-ok' : 'ts-player-count-warn'}`}>
              {hasEnough ? `✓ ${visible} players visible` : `⚠ Only ${visible} of ${required} expected`}
            </p>
          )
        })()}

        {/* Team counts */}
        <div className="ts-counts">
          <span className="ts-count ts-count-A">Team A · {counts.A} tracks</span>
          <span className="ts-count ts-count-B">Team B · {counts.B} tracks</span>
          <span className="ts-count ts-count-skip">Skipped · {counts.skip}</span>
          <span className="ts-count ts-count-pending">Unassigned · {counts[''] || 0}</span>
        </div>

        {/* Progress / ready indicator */}
        {totalPlayers > 0 && (
          isComplete
            ? <p className="ts-ready-badge">✓ All {totalPlayers} players identified — ready to analyse</p>
            : <p className="ts-progress">{assignedIds.size} / {totalPlayers} players identified</p>
        )}

        {labeledFrames.length > 1 && (
          <p className="ts-frames-count">
            {labeledFrames.length} frames labeled — same player number links tracks across frames
          </p>
        )}
      </header>

      {/* Thumbnail strip */}
      {candidates.length > 0 && (
        <div className="ts-candidates">
          <p className="ts-candidates-label">
            Click a frame to label it — label multiple frames for better accuracy:
          </p>
          <div className="ts-candidates-strip">
            {candidates.map(c => {
              const isLabeled  = labeledFrames.some(f => f.frameIdx === c.frame_idx)
              const isComplete = isLabeled && frameCompletion[c.frame_idx]
              const isActive   = c.frame_idx === activeFrameIdx
              const isDisabled = refreshing || submitting
              return (
                <div
                  key={c.frame_idx}
                  role="button"
                  tabIndex={isDisabled ? -1 : 0}
                  className={[
                    'ts-candidate-thumb',
                    isActive    ? 'ts-candidate-active'   : '',
                    isComplete  ? 'ts-candidate-labeled'  : '',
                    isLabeled && !isComplete ? 'ts-candidate-partial' : '',
                    isDisabled  ? 'ts-candidate-disabled' : '',
                  ].join(' ')}
                  onClick={() => !isDisabled && selectFrame(c.frame_idx)}
                  onKeyDown={e => { if (!isDisabled && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); selectFrame(c.frame_idx) } }}
                  title={`${c.player_count} players · ${isComplete ? 'fully labeled ✓' : isLabeled ? 'partially labeled' : 'click to label'}`}
                >
                  <img src={`data:image/jpeg;base64,${c.image_b64}`} alt={`Frame ${c.frame_idx}`} />
                  <span className="ts-candidate-count">{c.player_count} players</span>
                  {isComplete && <span className="ts-candidate-check">✓</span>}
                  {isLabeled && !isComplete && <span className="ts-candidate-partial-badge">…</span>}
                  {isLabeled && (
                    <button
                      type="button"
                      className="ts-candidate-remove"
                      title="Remove this frame"
                      onClick={e => { e.stopPropagation(); removeFrame(c.frame_idx) }}
                    >×</button>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* Active frame assignment area */}
      <div className="ts-frame-wrap">
        {!activeData && (
          <p className="ts-empty" style={{ padding: '2rem' }}>
            No frame selected — click a frame in the strip above to label it.
          </p>
        )}
        {activeData && (
          <img
            ref={imageRef}
            src={`data:image/jpeg;base64,${activeData.image_b64}`}
            alt="Seed frame"
            className="ts-frame"
            draggable={false}
          />
        )}
        {renderSize.w > 0 && players.map(p => {
          const cur = activeAssignments[String(p.track_id)] || ''
          const cls = playerClass(cur)
          const [x1, y1, x2, y2] = p.bbox
          return (
            <button
              key={p.track_id}
              type="button"
              className={`ts-bbox ts-bbox-${cls}`}
              style={{ left: x1*sx, top: y1*sy, width: (x2-x1)*sx, height: (y2-y1)*sy }}
              onClick={() => cyclePlayer(p)}
              aria-label={`Player ${p.display_id ?? p.track_id}, assigned: ${cur || 'none'}`}
            >
              <span className="ts-bbox-label">
                {cur && cur !== 'skip' ? `#${cur}` : cur === 'skip' ? 'Skip' : `?${p.display_id ?? p.track_id}`}
              </span>
            </button>
          )
        })}
      </div>

      {/* Player ID reference strip */}
      {totalPlayers > 0 && (
        <div className="ts-player-ref">
          {[0, 1].map(teamIdx => {
            const teamLetter = teamIdx === 0 ? 'A' : 'B'
            return (
              <div key={teamIdx} className={`ts-player-ref-team ts-player-ref-team-${teamLetter}`}>
                <span className="ts-player-ref-label">Team {teamLetter}</span>
                <div className="ts-player-ref-cards">
                  {Array.from({ length: ppt }, (_, i) => {
                    const id = String(teamIdx * ppt + i + 1)
                    const crop = playerCrops[id]
                    return (
                      <div key={id} className={`ts-player-ref-card${assignedIds.has(id) ? ' ts-player-ref-done' : ''}`}>
                        <div
                          className={`ts-player-ref-thumb${crop ? ' ts-player-ref-thumb-clickable' : ''}`}
                          onClick={crop ? () => setLightbox({ src: crop, playerId: id }) : undefined}
                          title={crop ? `Click to enlarge #${id}` : undefined}
                        >
                          {crop
                            ? <img src={crop} alt={`Player ${id}`} />
                            : <span className="ts-player-ref-empty">?</span>
                          }
                          {assignedIds.has(id) && <span className="ts-player-ref-check">✓</span>}
                        </div>
                        <span className="ts-player-ref-num">#{id}</span>
                      </div>
                    )
                  })}
                </div>
              </div>
            )
          })}
        </div>
      )}

      {/* Mobile dropdown list */}
      <div className="ts-list">
        {players.map(p => {
          const cur = activeAssignments[String(p.track_id)] || ''
          const cls = playerClass(cur)
          return (
            <div key={p.track_id} className="ts-list-row">
              <span className="ts-list-tag">?{p.display_id ?? p.track_id}</span>
              <select
                value={cur}
                onChange={e => setPlayer(p, e.target.value)}
                className={`ts-select ts-select-${cls}`}
              >
                <option value="">Unassigned</option>
                {dropdownOptions.map(o => (
                  <option key={o.value} value={o.value}>{o.label}</option>
                ))}
                <option value="skip">Skip (referee/spectator)</option>
              </select>
            </div>
          )
        })}
        {players.length === 0 && (
          <p className="ts-empty">No players detected — try a different frame from the strip above.</p>
        )}
      </div>

      {error && <p className="ts-error">{error}</p>}

      <div className="ts-actions">
        <button type="button" className="btn btn-primary" disabled={!canSubmit} onClick={submit}>
          {submitting ? 'Starting…' : `Start Analysis${labeledFrames.length > 1 ? ` (${labeledFrames.length} frames)` : ''}`}
        </button>
        <button type="button" className="btn btn-secondary" onClick={onCancel}>Cancel</button>
      </div>

      {/* Lightbox */}
      {lightbox && (
        <div className="ts-lightbox" onClick={() => setLightbox(null)}>
          <div className="ts-lightbox-inner" onClick={e => e.stopPropagation()}>
            <img src={lightbox.src} alt={`Player ${lightbox.playerId}`} className="ts-lightbox-img" />
            <p className="ts-lightbox-label">#{lightbox.playerId}</p>
            <button type="button" className="ts-lightbox-close" onClick={() => setLightbox(null)}>×</button>
          </div>
        </div>
      )}
    </div>
  )
}
