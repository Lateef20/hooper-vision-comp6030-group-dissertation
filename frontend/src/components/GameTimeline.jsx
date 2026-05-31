import { useRef, useState } from 'react'
import './GameTimeline.css'

const COLOUR_A = '#f87171'
const COLOUR_B = '#60a5fa'

function fmt(s) {
  const m = Math.floor(s / 60)
  const sec = Math.floor(s % 60)
  return `${m}:${sec.toString().padStart(2, '0')}`
}

export default function GameTimeline({ shotLog = [], duration = 0, onSeek }) {
  const wrapRef = useRef(null)
  const [tooltip, setTooltip] = useState(null) // { pct, shot }

  if (!duration || shotLog.length === 0) return null

  // Compute running score at each shot event
  let scoreA = 0, scoreB = 0
  const enriched = shotLog.map(shot => {
    if (shot.outcome === 'make') {
      if (shot.team === 'A') scoreA += 2
      else scoreB += 2
    }
    return { ...shot, scoreA, scoreB }
  })

  const shotsA = enriched.filter(s => s.team === 'A')
  const shotsB = enriched.filter(s => s.team === 'B')

  const renderDots = (shots, colour) =>
    shots.map((shot, i) => {
      const pct = Math.min((shot.timestamp_s / duration) * 100, 99.5)
      const isMake = shot.outcome === 'make'
      return (
        <button
          key={i}
          className={`gtl-dot ${isMake ? 'gtl-dot-make' : 'gtl-dot-miss'}`}
          style={{
            left: `${pct}%`,
            borderColor: colour,
            background: isMake ? colour : 'transparent',
          }}
          onClick={() => onSeek?.(shot.timestamp_s)}
          onMouseEnter={() => setTooltip({ pct, shot })}
          onMouseLeave={() => setTooltip(null)}
          aria-label={`Team ${shot.team} ${shot.outcome} at ${fmt(shot.timestamp_s)}`}
        >
          {!isMake && <span className="gtl-dot-inner" style={{ background: colour }} />}
        </button>
      )
    })

  // Tick marks every ~10% (evenly distributed time labels)
  const tickCount = 5
  const ticks = Array.from({ length: tickCount + 1 }, (_, i) => ({
    pct: (i / tickCount) * 100,
    label: fmt((i / tickCount) * duration),
  }))

  return (
    <div className="gtl-wrap" ref={wrapRef}>
      <h3 className="gtl-section-title">Game Timeline</h3>

      {/* Team A lane */}
      <div className="gtl-row">
        <span className="gtl-label" style={{ color: COLOUR_A }}>A</span>
        <div className="gtl-lane">
          <div className="gtl-track" style={{ background: `${COLOUR_A}33` }} />
          {renderDots(shotsA, COLOUR_A)}
        </div>
      </div>

      {/* Team B lane */}
      <div className="gtl-row">
        <span className="gtl-label" style={{ color: COLOUR_B }}>B</span>
        <div className="gtl-lane">
          <div className="gtl-track" style={{ background: `${COLOUR_B}33` }} />
          {renderDots(shotsB, COLOUR_B)}
        </div>
      </div>

      {/* Time axis */}
      <div className="gtl-axis">
        <div className="gtl-axis-spacer" />
        <div className="gtl-axis-track">
          {ticks.map(({ pct, label }) => (
            <span
              key={pct}
              className="gtl-tick"
              style={{ left: `${pct}%` }}
            >
              {label}
            </span>
          ))}
        </div>
      </div>

      {/* Legend */}
      <div className="gtl-legend">
        <span className="gtl-legend-item">
          <span className="gtl-legend-dot gtl-legend-make" />
          Make
        </span>
        <span className="gtl-legend-item">
          <span className="gtl-legend-dot gtl-legend-miss" />
          Miss
        </span>
      </div>

      {/* Tooltip — rendered once, floats over the correct lane */}
      {tooltip && (
        <div
          className="gtl-tooltip"
          style={{ left: `calc(${tooltip.pct}% + 2rem)` }}
        >
          <span
            className="gtl-tt-team"
            style={{ color: tooltip.shot.team === 'A' ? COLOUR_A : COLOUR_B }}
          >
            Team {tooltip.shot.team}
          </span>
          {tooltip.shot.identity != null && (
            <span className="gtl-tt-player">#{tooltip.shot.identity}</span>
          )}
          <span className="gtl-tt-time">{fmt(tooltip.shot.timestamp_s)}</span>
          <span className={`gtl-tt-outcome ${tooltip.shot.outcome}`}>
            {tooltip.shot.outcome.toUpperCase()}
          </span>
          <span className="gtl-tt-score">
            {tooltip.shot.scoreA}–{tooltip.shot.scoreB}
          </span>
        </div>
      )}
    </div>
  )
}
