/**
 * Sub-components and shared constants for the ShotFeedback page.
 * Extracted here to keep ShotFeedback.jsx focused on page-level state.
 */
import { useEffect, useMemo, useRef } from 'react'
import client from '../api/client'

export const MISSING = '—'

export const METRIC_META = {
  release_angle:   { label: 'Release Angle (ball trajectory)', unit: '°',  format: 'int' },
  forearm_angle:   { label: 'Release Angle (forearm)',         unit: '°',  format: 'int' },
  elbow_angle:     { label: 'Elbow Angle at Release',          unit: '°',  format: 'int' },
  release_height:  { label: 'Release Height',                  unit: '',   format: 'percent_from_top' },
  follow_through:  { label: 'Follow-Through',                  unit: '',   format: 'bool' },
  knee_bend:       { label: 'Knee Bend (load phase)',          unit: '°',  format: 'int' },
  lateral_drift:   { label: 'Lateral Drift on Jump',           unit: ' sw', format: 'signed2' },
  landing:         { label: 'Landing Position',                unit: ' sw', format: 'signed2' },
  ball_spin:       { label: 'Ball Spin',                       unit: '',   format: 'spin' },
  head_stability:  { label: 'Head Stability',                  unit: '',   format: 'sigma' },
  pocket:          { label: 'Shot Pocket Position',            unit: '',   format: 'pocket' },
}

export const METRIC_ORDER = [
  'release_angle', 'forearm_angle', 'elbow_angle', 'release_height',
  'follow_through', 'knee_bend', 'lateral_drift', 'landing',
  'ball_spin', 'head_stability', 'pocket',
]

export const STATUS_META = {
  measured:          null,
  estimated:         { label: '⚠ Estimated',         cls: 'sf-badge-yellow' },
  low_confidence:    { label: '⚠ Low confidence',    cls: 'sf-badge-yellow' },
  insufficient_data: { label: '⚠ Could not measure', cls: 'sf-badge-grey'   },
  missing:           { label: '⚠ Missing data',      cls: 'sf-badge-grey'   },
  not_applicable:    { label: 'Not applicable',      cls: 'sf-badge-grey'   },
}

export const VERDICT_META = {
  good:             { label: 'Good',          cls: 'sf-badge-green'  },
  very_stable:      { label: 'Very stable',   cls: 'sf-badge-green'  },
  stable:           { label: 'Stable',        cls: 'sf-badge-green'  },
  high:             { label: 'High',          cls: 'sf-badge-green'  },
  yes:              { label: 'Detected',      cls: 'sf-badge-green'  },
  very_consistent:  { label: 'Very consistent', cls: 'sf-badge-green' },
  consistent:       { label: 'Consistent',    cls: 'sf-badge-green'  },
  recorded:         { label: 'Recorded',      cls: 'sf-badge-grey'   },
  ok:               { label: 'OK',            cls: 'sf-badge-green'  },
  minor:            { label: 'Minor',         cls: 'sf-badge-yellow' },
  variable:         { label: 'Variable',      cls: 'sf-badge-yellow' },
  too_flat:         { label: 'Too flat',      cls: 'sf-badge-yellow' },
  too_steep:        { label: 'Too steep',     cls: 'sf-badge-yellow' },
  too_bent:         { label: 'Too bent',      cls: 'sf-badge-yellow' },
  too_straight:     { label: 'Too straight',  cls: 'sf-badge-yellow' },
  over_bending:     { label: 'Over-bending',  cls: 'sf-badge-yellow' },
  barely_bending:   { label: 'Barely bending', cls: 'sf-badge-yellow' },
  low:              { label: 'Low',           cls: 'sf-badge-yellow' },
  no:               { label: 'Not detected',  cls: 'sf-badge-red'    },
  excessive:        { label: 'Excessive',     cls: 'sf-badge-red'    },
  inconsistent:     { label: 'Inconsistent',  cls: 'sf-badge-red'    },
  backspin:         { label: 'Backspin',      cls: 'sf-badge-green'  },
  topspin_or_sidespin: { label: 'Top/side spin', cls: 'sf-badge-yellow' },
  inconclusive:     { label: 'Inconclusive',  cls: 'sf-badge-grey'   },
}

export const OUTCOME_META = {
  make:    { label: 'MAKE',    cls: 'sf-badge-green' },
  miss:    { label: 'MISS',    cls: 'sf-badge-red'   },
  unknown: { label: 'Unknown', cls: 'sf-badge-grey'  },
}

// ── Helpers ───────────────────────────────────────────────────────────────────

export function fmtDuration(sec) {
  const m = Math.floor(sec / 60).toString().padStart(2, '0')
  const s = (sec % 60).toString().padStart(2, '0')
  return `${m}:${s}`
}

export function fmtTimestamp(frame, fps) {
  if (frame == null || !fps) return MISSING
  const sec = frame / fps
  const m  = String(Math.floor(sec / 60)).padStart(2, '0')
  const s  = String(Math.floor(sec % 60)).padStart(2, '0')
  const cs = String(Math.floor((sec % 1) * 100)).padStart(2, '0')
  return `${m}:${s}.${cs}`
}

export function formatMetricValue(metric, meta) {
  const v = metric?.value
  if (v == null) return MISSING
  switch (meta?.format) {
    case 'int':
      return typeof v === 'number' ? `${Math.round(v)}${meta.unit}` : MISSING
    case 'percent_from_top':
      return typeof v === 'number' ? `${Math.round(v * 100)}% from top` : MISSING
    case 'bool':
      return v ? 'Yes' : 'No'
    case 'signed2':
      return typeof v === 'number'
        ? `${v >= 0 ? '+' : ''}${v.toFixed(2)}${meta.unit}`
        : MISSING
    case 'spin':
      return metric.verdict ? metric.verdict.replace(/_/g, ' ') : MISSING
    case 'sigma':
      return typeof v === 'number' ? `σ=${v.toFixed(2)}` : MISSING
    case 'pocket':
      if (v && typeof v === 'object' && 'dx' in v) {
        return `(${v.dx >= 0 ? '+' : ''}${v.dx.toFixed(2)}, ${v.dy >= 0 ? '+' : ''}${v.dy.toFixed(2)})`
      }
      return MISSING
    default:
      return String(v)
  }
}

// ── Components ────────────────────────────────────────────────────────────────

export function Badge({ meta }) {
  if (!meta) return null
  return <span className={`sf-badge ${meta.cls}`}>{meta.label}</span>
}

export function MetricCard({ name, metric, fps, onJump }) {
  const meta = METRIC_META[name]
  if (!meta) return null

  const verdictMeta = VERDICT_META[metric.verdict] || null
  const statusMeta  = STATUS_META[metric.status]   || null
  const valueText   = formatMetricValue(metric, meta)
  const canJump     = metric.frame != null && fps > 0
  const ts          = canJump ? fmtTimestamp(metric.frame, fps) : null

  return (
    <div className="sf-metric-card">
      {metric.image_url ? (
        <div className="sf-metric-thumb-wrap">
          <img
            className="sf-metric-thumb"
            src={`${client.defaults.baseURL}${metric.image_url}`}
            alt={`${meta.label} breakdown`}
            loading="lazy"
          />
        </div>
      ) : (
        <div className="sf-metric-thumb-placeholder">No frame available</div>
      )}
      <div className="sf-metric-body">
        <div className="sf-metric-header">
          <span className="sf-metric-label">{meta.label}</span>
          {verdictMeta && <Badge meta={verdictMeta} />}
        </div>
        <div className="sf-metric-value">{valueText}</div>
        {metric.detail && <p className="sf-metric-detail">{metric.detail}</p>}
        <div className="sf-metric-footer">
          {statusMeta && <Badge meta={statusMeta} />}
          {canJump && (
            <button type="button" className="sf-jump-btn" onClick={() => onJump(metric.frame / fps)}>
              Jump to {ts}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

function TimingRow({ label, entry, fps, onJump }) {
  if (!entry) return null
  if (entry.value == null && (entry.status === 'missing' || entry.status === 'insufficient_data')) {
    return null
  }
  const statusMeta = STATUS_META[entry.status] || null
  const v          = entry.value
  const canJump    = entry.frame != null && fps > 0
  return (
    <div className="sf-timing-row">
      <span className="sf-timing-label">{label}</span>
      <span className="sf-timing-value">
        {v != null ? `${v}ms` : MISSING}
        {statusMeta && <Badge meta={statusMeta} />}
      </span>
      {canJump && (
        <button type="button" className="sf-jump-btn sf-jump-btn-small" onClick={() => onJump(entry.frame / fps)}>
          ▶ {fmtTimestamp(entry.frame, fps)}
        </button>
      )}
    </div>
  )
}

export function TimingPanel({ timing, fps, onJump }) {
  if (!timing) return null
  const entries = [timing.setup_duration_ms, timing.time_airborne_ms, timing.jump_to_release_ms]
  const anyVisible = entries.some(
    (e) => e && !(e.value == null && (e.status === 'missing' || e.status === 'insufficient_data'))
  )
  if (!anyVisible) return null
  return (
    <div className="sf-timing-panel">
      <p className="sf-section-title">Shot Timing</p>
      <TimingRow label="Setup duration"  entry={timing.setup_duration_ms}  fps={fps} onJump={onJump} />
      <TimingRow label="Air time"        entry={timing.time_airborne_ms}   fps={fps} onJump={onJump} />
      <TimingRow label="Jump → Release"  entry={timing.jump_to_release_ms} fps={fps} onJump={onJump} />
    </div>
  )
}

export function ShotBlock({ shot, onJump }) {
  const outcomeMeta = OUTCOME_META[shot.shot_outcome] || OUTCOME_META.unknown
  const orderedMetrics = useMemo(() => {
    const out = []
    for (const name of METRIC_ORDER) {
      const m = shot.metrics?.[name]
      if (!m || m.value == null) continue
      out.push([name, m])
    }
    return out
  }, [shot.metrics])

  return (
    <div className="sf-shot-block">
      <div className="sf-shot-block-header">
        <div className="sf-shot-block-head-left">
          <span className="sf-shot-pill">Shot {shot.shot_index}</span>
          <Badge meta={outcomeMeta} />
          <span className="sf-shot-frames">frames {shot.frame_start}–{shot.frame_end}</span>
        </div>
        <div>
          <span className="sf-shot-secondary">
            Ball seen in {shot.ball_detections} frames · Hoop {shot.hoop_detected ? 'detected' : 'not detected'}
          </span>
        </div>
      </div>
      <TimingPanel timing={shot.timing} fps={shot.fps} onJump={onJump} />
      <div className="sf-metric-grid">
        {orderedMetrics.map(([name, m]) => (
          <MetricCard key={name} name={name} metric={m} fps={shot.fps} onJump={onJump} />
        ))}
      </div>
      {shot.feedback?.length > 0 && (
        <div className="sf-coaching">
          <p className="sf-section-title">Coaching Notes</p>
          <ul className="sf-coaching-list">
            {shot.feedback.map((f) => <li key={f}>{f}</li>)}
          </ul>
        </div>
      )}
    </div>
  )
}

export function ShotPagination({ shots, currentIndex, onSelect }) {
  const activeRef = useRef(null)
  useEffect(() => {
    activeRef.current?.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' })
  }, [currentIndex])

  return (
    <div className="sf-shot-pagination" role="tablist" aria-label="Shot navigation">
      <button
        type="button"
        className="sf-shot-nav-btn"
        onClick={() => onSelect(Math.max(0, currentIndex - 1))}
        disabled={currentIndex <= 0}
        aria-label="Previous shot"
      >
        ‹ Prev
      </button>
      <div className="sf-shot-pills">
        {shots.map((shot, idx) => {
          const active = idx === currentIndex
          return (
            <button
              key={shot.shot_index}
              ref={active ? activeRef : null}
              type="button"
              role="tab"
              aria-selected={active}
              className={`sf-shot-pill-btn ${active ? 'sf-shot-pill-btn-active' : ''}`}
              onClick={() => onSelect(idx)}
            >
              <span
                className={`sf-shot-pill-dot ${shot.shot_outcome === 'make' ? 'sf-shot-pill-dot-make' : 'sf-shot-pill-dot-miss'}`}
                aria-hidden="true"
              />
              Shot {shot.shot_index}
            </button>
          )
        })}
      </div>
      <button
        type="button"
        className="sf-shot-nav-btn"
        onClick={() => onSelect(Math.min(shots.length - 1, currentIndex + 1))}
        disabled={currentIndex >= shots.length - 1}
        aria-label="Next shot"
      >
        Next ›
      </button>
    </div>
  )
}

export function SummaryCard({ summary }) {
  const { total_shots, makes, misses, make_pct, avg_release_angle, pocket_consistency } = summary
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
        {pocket_consistency && (
          <div className="sf-summary-big">
            <span className="sf-summary-num">{pocket_consistency.value}</span>
            <span className="sf-summary-label">
              pocket σ ({pocket_consistency.verdict.replace(/_/g, ' ')})
            </span>
          </div>
        )}
      </div>
    </div>
  )
}
