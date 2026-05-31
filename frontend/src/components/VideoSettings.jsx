import './VideoSettings.css';

const GAME_TYPES = ['1v1', '2v2', '3v3', '4v4', '5v5']

const SETTINGS_CONFIG = [
  {
    group: 'Overlays',
    items: [
      { key: 'boundingBoxes', label: 'Bounding Boxes', description: 'Draw boxes around detected players and ball' },
      { key: 'skeleton',      label: 'Skeleton / Pose', description: 'Show body keypoint skeleton overlay' },
      { key: 'labels',        label: 'Confidence Labels', description: 'Display class name and confidence score' },
    ],
  },
  {
    group: 'Tracking',
    items: [
      { key: 'playerId',  label: 'Player ID',   description: 'Show persistent player ID across frames' },
      { key: 'ballTrail', label: 'Ball Trail',   description: 'Show ball movement trail across recent frames' },
    ],
  },
  {
    group: 'Performance',
    items: [
      {
        key: 'inferEveryFrame',
        label: 'Full Accuracy Mode',
        description: 'Run AI inference on every frame',
        info: 'By default, YOLO runs on every 3rd frame for ~3× faster processing — detections are reused between runs. Enabling this runs inference on every frame for higher accuracy at the cost of significantly longer processing time.',
      },
    ],
  },
]

function InfoTooltip({ text }) {
  return (
    <span className="vs-info-wrap" onClick={(e) => e.stopPropagation()}>
      <span className="vs-info-icon" tabIndex={0} aria-label="More information">ℹ</span>
      <span className="vs-info-tooltip" role="tooltip">{text}</span>
    </span>
  )
}

function ToggleRow({ label, description, info, checked, onChange, disabled = false }) {
  return (
    <div
      className={`vs-row${disabled ? ' vs-row-disabled' : ''}`}
      onClick={() => !disabled && onChange(!checked)}
    >
      <div className="vs-row-text">
        <span className="vs-row-label">
          {label}
          {info && <InfoTooltip text={info} />}
        </span>
        {description && <span className="vs-row-desc">{description}</span>}
      </div>
      <button
        className={`vs-toggle ${checked ? 'vs-toggle-on' : ''}`}
        onClick={(e) => { e.stopPropagation(); !disabled && onChange(!checked) }}
        aria-label={`Toggle ${label}`}
        aria-pressed={checked}
        disabled={disabled}
      >
        <span className="vs-toggle-thumb" />
      </button>
    </div>
  )
}

export default function VideoSettings({
  settings,
  onChange,
  teamMode = false,
  onTeamModeChange,
  gameType = '3v3',
  onGameTypeChange,
  jerseyColourMode = false,
  onJerseyColourModeChange,
  travelDetection = false,
  onTravelDetectionChange,
}) {
  const toggle = (key) => onChange({ ...settings, [key]: !settings[key] })

  return (
    <div className="vs-panel">
      <div className="vs-header">
        <span className="vs-icon">⚙</span>
        <span className="vs-title">Settings</span>
        <span className="vs-subtitle">Configure analysis mode and output video</span>
      </div>

      <div className="vs-body">

        {/* ── Analysis Mode ─────────────────────────────────────────── */}
        <div className="vs-group">
          <p className="vs-group-label">Analysis Mode</p>

          <ToggleRow
            label="Team Mode"
            description="Track both teams and score the game"
            checked={teamMode}
            onChange={onTeamModeChange}
          />

          {teamMode && (
            <>
              <div className="vs-pills-row">
                {GAME_TYPES.map(t => (
                  <button
                    key={t}
                    type="button"
                    className={`vs-pill${t === gameType ? ' vs-pill-active' : ''}`}
                    onClick={() => onGameTypeChange(t)}
                  >
                    {t}
                  </button>
                ))}
              </div>

              <ToggleRow
                label="Auto-detect teams by jersey colour"
                description="Works best when teams wear clearly different colours"
                checked={jerseyColourMode}
                onChange={onJerseyColourModeChange}
              />
            </>
          )}

          <ToggleRow
            label="Double Dribble Detection"
            description="Detect illegal double dribbles using pose estimation"
            checked={travelDetection}
            onChange={onTravelDetectionChange}
          />
        </div>

        {/* ── Display / Performance settings ───────────────────────── */}
        {SETTINGS_CONFIG.map(({ group, items }) => (
          <div key={group} className="vs-group">
            <p className="vs-group-label">{group}</p>
            {items.map(({ key, label, description, info }) => (
              <ToggleRow
                key={key}
                label={label}
                description={description}
                info={info}
                checked={settings[key]}
                onChange={() => toggle(key)}
              />
            ))}
          </div>
        ))}

      </div>
    </div>
  )
}

export const defaultVideoSettings = {
  boundingBoxes:   true,
  skeleton:        true,
  labels:          true,
  playerId:        false,
  ballTrail:       false,
  inferEveryFrame: false,
}
