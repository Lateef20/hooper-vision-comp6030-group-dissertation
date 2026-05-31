# Changelog — commit 6c76fa2

> Branch: `feature/shot-feedback`  
> "Integrating both team tracker and double dribble tracker. Modified pages to work on mobile"

---

## Backend

### `travel_detection_service.py` — full refactor into `TravelDetector` class

**Old design:** single `travel_detection()` function that owned the entire video loop —
it opened the video file, ran YOLO tracking, wrote the output MP4, handled job-state
mutations, and uploaded to R2. This meant travel detection was always a separate,
exclusive pipeline; you couldn't run it alongside team mode.

**New design:** `TravelDetector` is a stateful, per-video post-processor with a clean
`process_frame()` API that any pipeline can call.

Key changes:

- **Lazy model loading via `_ensure_models()`** — the pose model and action classifier
  are now loaded once (thread-locked) on first `TravelDetector` instantiation, not at
  server startup. This removes VRAM burn on jobs that don't use travel detection.

- **Per-detector Hydra tracker** — `best_repacked.pt` is loaded once *per job* inside
  `TravelDetector.__init__()`. The pose and action models are shared globals, but the
  tracker must be per-instance because `persist=True` stores per-track state inside
  the model object. Concurrent jobs would corrupt each other's track IDs if they shared
  one tracker instance.

- **`process_frame(raw_frame, annotated_frame) -> np.ndarray`** — the new public API.
  Takes the raw (unannotated) frame for Hydra tracking and the already-YOLO-annotated
  frame from the main pipeline, draws travel overlays on top, and returns it. The caller
  never drops a frame: if Hydra finds nothing, `annotated_frame` is returned unchanged.

- **Keypoint buffer clamping** — buffer is capped at 544 values (16 frames × 17 joints ×
  2 normalised coordinates). Previously it could grow unboundedly if the `== 544`
  classification branch never fired (e.g. the player stayed in possession for many frames
  without triggering the window).

- **`log_summary()`** — called once at end of the video to emit a one-line summary:
  total frames processed, frames with possession detected, action windows classified,
  and double dribbles found.

- **All `print()` calls replaced with `logging`** — possession changes, action
  classifications, and double-dribble events now go to the structured logger at the
  appropriate level (`debug` for possession changes, `info` for classifications,
  `warning` for violations).

- **Removed:** global model instantiation at import time, the old procedural
  `travel_detection()` function, all job-state management (now lives in the router).

---

### `routers/video.py` — travel detection integrated into main pipelines

- **Removed `_process_video_travel()`** — the separate travel-only processing path is
  gone. Travel detection is now a boolean flag on the existing pipelines, not its own
  code path.

- **`_process_video()` gains `travel_mode: bool = False`** — when `True`, a
  `TravelDetector` is instantiated before the frame loop. Each frame is processed as:
  1. YOLO inference → `draw_annotations()` → `annotated`
  2. `detector.process_frame(raw_frame, annotated)` → frame written to disk

- **Team mode + travel detection** — `_process_team_mode_phase_2()` now accepts a
  `frame_callback: Callable[[np.ndarray, np.ndarray], np.ndarray] | None` parameter.
  When travel detection is enabled, `detector.process_frame` is passed as the callback
  and called after team-mode overlays are drawn per frame. Both modes can now run
  simultaneously on the same video output.

- **New form field `travel_detection_enabled`** on the `POST /video/upload` endpoint.
  Stored as `"travel_detection"` in the job dict and returned in `GET /video/progress`.

- **Top-level import removed** — `travel_detection_service` is now imported lazily
  inside the functions that need it, so the heavy models don't load on server startup
  for every process.

- **Unmatched MAKE events added to shot log** — makes from the ball-in-hand fallback
  (where a BIB fired but no PS passed the basket-zone gate) were previously invisible
  in the per-team shot breakdown. They are now appended and sorted in with attributed
  shot attempts.

- **Removed `_cleanup_files()` helper** — was a duplicate of `cleanup_files` imported
  from `jobs.py`.

---

### `services/team_tracking/pipeline.py` — frame callback hook

`run_team_mode_phase_2()` gained one optional parameter:

```python
frame_callback: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
```

After `_draw_frame_team_overlay()` finishes on each frame, if `frame_callback` is set the
result is piped through it (`out = frame_callback(frame, out)`) before being written.
This is the single composability hook that lets travel detection layer on top of team mode
without either pipeline knowing about the other.

---

## Frontend

### `VideoSettings.jsx` — unified settings panel

- **Extracted `ToggleRow` sub-component** — all toggle rows (previously inline `div`
  blocks) are now rendered through a single component with `label`, `description`, `info`,
  `checked`, `onChange`, and `disabled` props.

- **Now owns all analysis-mode state** via new props:
  `teamMode / onTeamModeChange`, `gameType / onGameTypeChange`,
  `jerseyColourMode / onJerseyColourModeChange`, `travelDetection / onTravelDetectionChange`.

- **New "Analysis Mode" group** at the top of the panel containing:
  - Team Mode toggle (expands to show game-type pill row + jersey colour toggle)
  - **Double Dribble Detection toggle** — first time this option appears in the UI

- **`GAME_TYPES` constant moved here** from `Upload.jsx`.

- Panel header renamed from "Display Settings" to "Settings".

---

### `Upload.jsx` — simplified, delegates to VideoSettings

- Removed the inline team-mode toggle block (±60 lines); team mode settings now live
  entirely inside `VideoSettings`.
- `VideoSettings` is now always rendered when the job is not running (was previously
  conditional on `!teamMode`, hiding it when team mode was on).
- Added `travelDetection` state, reset to `false` on job reset.
- `travel_detection_enabled` form field appended to `FormData` before upload.
- Session storage now persists `gameType`, `jerseyColourMode`, `travelDetection`, and
  the full `settings` object alongside existing fields.

---

### `Replay.jsx` — settings badges on session cards

Selected sessions now show a badge strip indicating which options were active:

| Badge | Colour |
|---|---|
| Team Mode · `gameType` | Orange |
| Jersey Auto-Detect | Orange |
| Double Dribble Detection | Purple |
| Full Accuracy / Skeleton / Player ID / Ball Trail | Blue |
| No Bounding Boxes / No Labels | Muted |

---

### `Navbar.jsx` — hamburger menu for mobile

Added a three-bar hamburger button that toggles `menuOpen` state. On small screens the
nav links collapse behind it. Clicking any nav link closes the menu automatically.

---

### `TeamScorePanel.jsx` + `Upload.css` — mobile scrolling and touch targets

- Stats table wrapped in `.team-stats-table-wrap` (`overflow-x: auto;
  -webkit-overflow-scrolling: touch`) so it scrolls horizontally on narrow phones
  instead of overflowing the layout.
- `.team-shot-row` gets `min-height: 44px` for a touch-friendly tap target.
- New `@media (max-width: 480px)` rule: score header stacks vertically, game-type pills
  stretch to fill available width.
