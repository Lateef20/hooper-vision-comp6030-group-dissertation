import './VideoSettings.css';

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
      { key: 'playerId',    label: 'Player ID', description: 'Show persistent player ID across frames' },
      { key: 'ballTrail',   label: 'Ball Trail', description: 'Show ball movement trail across recent frames' },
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

export default function VideoSettings({ settings, onChange }) {
  const toggle = (key) => onChange({ ...settings, [key]: !settings[key] })

  return (
    <div className="vs-panel">
      <div className="vs-header">
        <span className="vs-icon">⚙</span>
        <span className="vs-title">Display Settings</span>
        <span className="vs-subtitle">Customise what gets rendered on the output video</span>
      </div>

      <div className="vs-body">
        {SETTINGS_CONFIG.map(({ group, items }) => (
          <div key={group} className="vs-group">
            <p className="vs-group-label">{group}</p>
            {items.map(({ key, label, description, info }) => (
              <div key={key} className="vs-row" onClick={() => toggle(key)}>
                <div className="vs-row-text">
                  <span className="vs-row-label">
                    {label}
                    {info && <InfoTooltip text={info} />}
                  </span>
                  <span className="vs-row-desc">{description}</span>
                </div>
                <button
                  className={`vs-toggle ${settings[key] ? 'vs-toggle-on' : ''}`}
                  onClick={(e) => { e.stopPropagation(); toggle(key) }}
                  aria-label={`Toggle ${label}`}
                >
                  <span className="vs-toggle-thumb" />
                </button>
              </div>
            ))}
          </div>
        ))}
      </div>
    </div>
  )
}

// Default settings export so Upload.jsx can initialise state easily
export const defaultVideoSettings = {
  boundingBoxes:   true,
  skeleton:        true,
  labels:          true,
  playerId:        false,
  ballTrail:       false,
  inferEveryFrame: false,
}
