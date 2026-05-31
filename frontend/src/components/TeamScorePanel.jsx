import { useEffect, useState } from 'react'
import { baseURL } from '../api/client'

export default function TeamScorePanel({ score, stats, shotLog = [], autoAssigned = false, onSeek, timeline }) {
  const [swapped, setSwapped] = useState(false)
  const [lightbox, setLightbox] = useState(null)

  const rawA = score?.A ?? 0
  const rawB = score?.B ?? 0
  const a = swapped ? rawB : rawA
  const b = swapped ? rawA : rawB
  const winner = a === b ? null : (a > b ? 'A' : 'B')

  useEffect(() => {
    if (!lightbox) return
    const onKey = (e) => { if (e.key === 'Escape') setLightbox(null) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [lightbox])

  const swapTeam = (t) => {
    if (!swapped) return t
    if (t === 'A') return 'B'
    if (t === 'B') return 'A'
    return t
  }

  const rows = (stats || []).slice().sort((x, y) => {
    const teamRank = (t) => (t === 'A' ? 0 : t === 'B' ? 1 : 2)
    const ta = swapTeam(x.team)
    const tb = swapTeam(y.team)
    return teamRank(ta) - teamRank(tb)
        || (y.makes - x.makes)
        || (y.shots - x.shots)
  })

  return (
    <div className="team-score-panel">
      <div className="team-score-header">
        <div className={`team-score-cell team-A ${winner === 'A' ? 'team-winner' : ''}`}>
          <span className="team-label">Team A</span>
          <span className="team-num">{a}</span>
        </div>
        <div className="team-score-dash">—</div>
        <div className={`team-score-cell team-B ${winner === 'B' ? 'team-winner' : ''}`}>
          <span className="team-label">Team B</span>
          <span className="team-num">{b}</span>
        </div>
      </div>

      {autoAssigned && (
        <div style={{ textAlign: 'center', marginBottom: '0.6rem' }}>
          <button
            type="button"
            onClick={() => setSwapped(s => !s)}
            style={{
              background: 'none',
              border: '1px solid var(--border, #444)',
              borderRadius: 6,
              padding: '0.3rem 0.8rem',
              color: 'var(--text-muted)',
              cursor: 'pointer',
              fontSize: '0.8rem',
            }}
          >
            Swap A ↔ B
          </button>
        </div>
      )}

      {timeline}

      {rows.length > 0 && (
        <div className="team-stats">
          <h3>Per-player stats</h3>
          <div className="team-stats-table-wrap">
          <table className="team-stats-table">
            <thead>
              <tr>
                <th>Player</th>
                <th>Team</th>
                <th>Shots</th>
                <th>Makes</th>
                <th>FG%</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(r => {
                const displayTeam = swapTeam(r.team)
                return (
                  <tr key={r.track_id}>
                    <td className="team-stats-player-cell">
                      {r.crop_url && (
                        <button
                          type="button"
                          className="team-stats-avatar-btn"
                          onClick={() => setLightbox(`${baseURL}${r.crop_url}`)}
                          aria-label={`Show full image of player ${r.track_id}`}
                        >
                          <img
                            src={`${baseURL}${r.crop_url}`}
                            alt={`Player ${r.track_id}`}
                            className="team-stats-avatar"
                          />
                        </button>
                      )}
                      <span>#{r.track_id}</span>
                    </td>
                    <td className={`team-cell team-cell-${displayTeam || 'none'}`}>
                      {displayTeam || '—'}
                    </td>
                    <td>{r.shots}</td>
                    <td>{r.makes}</td>
                    <td>{r.fg_pct == null ? '—' : `${r.fg_pct}%`}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          </div>
        </div>
      )}

      {shotLog.length > 0 && (
        <div className="team-shot-log">
          <h3>Shot log</h3>
          {shotLog.map((e) => {
            const ts = e.timestamp_s ?? 0
            const m = Math.floor(ts / 60)
            const sec = (ts % 60).toFixed(1)
            const timeLabel = m > 0 ? `${m}:${sec.padStart(4, '0')}` : `${sec}s`
            const displayTeam = swapTeam(e.team)
            return (
              <button key={`${e.team}-${ts}`} className="team-shot-row" onClick={() => onSeek?.(ts)}>
                {e.crop_url && (
                  <img src={`${baseURL}${e.crop_url}`} alt="" className="shot-avatar" />
                )}
                <span className="shot-time">{timeLabel}</span>
                <span className={`shot-team team-cell-${displayTeam || 'none'}`}>
                  Team {displayTeam ?? '?'}
                </span>
                {e.identity != null && (
                  <span className="shot-player">#{e.identity}</span>
                )}
                <span className={`shot-outcome ${e.outcome}`}>
                  {e.outcome === 'make' ? 'MAKE' : 'MISS'}
                </span>
              </button>
            )
          })}
        </div>
      )}

      {lightbox && (
        <div className="lightbox-backdrop" onClick={() => setLightbox(null)} role="presentation">
          <img
            src={lightbox}
            alt="Player full view"
            className="lightbox-img"
            onClick={(e) => e.stopPropagation()}
          />
          <button
            type="button"
            className="lightbox-close"
            onClick={() => setLightbox(null)}
            aria-label="Close"
          >×</button>
        </div>
      )}
    </div>
  )
}
