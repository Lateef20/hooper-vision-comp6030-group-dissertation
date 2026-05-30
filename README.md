# HoopsAI

**COMP6030 Final Year Group Project — University of Kent**
Team: Samuel Ametefe · Tobi · Lateef · Calvin

AI-powered basketball analysis. Upload a clip (or stream a webcam) and the
backend detects every ball, player, basket, and shooting motion, fits a
trajectory to each shot, runs full-frame pose estimation, and returns a
frame-by-frame breakdown of release mechanics, timing, drift, ball spin, and
more.

App name in code / UI: **Hooper Vision**.

---

## What's in the app

| Page         | Route        | What it does                                                                                           |
|--------------|--------------|--------------------------------------------------------------------------------------------------------|
| Menu         | `/`          | Landing page with links to each feature.                                                               |
| Upload       | `/upload`    | Drop in a clip — backend runs YOLO + tracking, returns an annotated MP4. Cancel / progress / download. |
| Shot Feedback| `/shot`      | Multi-shot biomechanics: arc, release angle, elbow, knee bend, follow-through, drift, ball spin, head stability, pocket consistency. Each metric is paired with an annotated frame you can click to scrub the video. |
| Live View    | `/live`      | WebSocket camera stream (work-in-progress).                                                            |
| Dashboard    | `/dashboard` | Stats overview (stub).                                                                                 |
| Replay       | `/replay`    | Past sessions stored in `localStorage` — re-play any annotated clip the server still has.              |
| Logs         | `/logs`      | Live server-log stream over WebSocket.                                                                 |

Two feature branches are in flight on top of `main` and stay independent:
* `feature/player-id-tracking` — jersey OCR + team classification
* `feature/shot-feedback` — the shot biomechanics pipeline above

---

## Tech stack

| Layer            | Stack                                                                  |
|------------------|------------------------------------------------------------------------|
| Backend          | FastAPI · Uvicorn · python-multipart · pydantic-settings               |
| Computer vision  | Ultralytics YOLO · OpenCV · PyTorch · BoT-SORT / ByteTrack             |
| Object storage   | Cloudflare R2 (optional — falls back to local disk)                    |
| Frontend         | React 18 · Vite · React Router v6 · Axios · native MediaRecorder       |

---

## Running the app

After completing the setup below, start both servers in one go from the project root:

**PowerShell (Windows):**
```powershell
.\start.ps1
```

**Git Bash / macOS / Linux:**
```bash
bash start.sh
```

* Backend → `http://localhost:8000` (Swagger UI at `/docs`)
* Frontend → `http://localhost:5173`

`Ctrl+C` stops both. If PowerShell blocks the script:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

---

## Setup

### 1. Clone

Set up an SSH key for Kent GitLab if you haven't already:

```bash
ssh-keygen -t ed25519 -C "your-kent-email@kent.ac.uk"
cat ~/.ssh/id_ed25519.pub   # paste into GitLab → User Settings → SSH Keys
```

```bash
git clone git@git.cs.kent.ac.uk:lj327/comp6030-group-project.git
cd comp6030-group-project
```

### 2. Backend

```powershell
# Windows
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

The root URL `http://localhost:8000` is intentionally empty (it's an API). Use
`/health` to confirm it's alive or `/docs` for the interactive Swagger UI.

### 3. Environment

Copy `backend/.env.example` → `backend/.env` and fill in the values shared with
the team. **All R2 keys are optional** — without them, processed videos are
stored on the local disk (and deleted on the next eviction sweep). See the
*Cloudflare R2* section below if you're configuring it from scratch.

### 4. Frontend

You need Node 20+ (LTS).

```bash
cd frontend
npm install
```

Then either `npm run dev` (or use the root `start.ps1` / `start.sh`).

---

## Backend tests

Tests live in `backend/tests/` and use `pytest`. From `backend/`:

```bash
python -m pytest tests/ -q
```

With coverage:

```bash
python -m pytest --cov=app --cov-report=term-missing tests/
python -m pytest --cov=app --cov-report=html tests/   # → backend/htmlcov/index.html
```

---

## Project structure

```
comp6030-group-project/
├── README.md
├── CLAUDE.md                   # workflow rules + model / pipeline reference (not committed)
├── start.ps1 / start.sh        # launchers for backend + frontend
├── .venv/                      # single Python venv for the whole project
├── backend/
│   ├── requirements.txt
│   ├── cfg/botsort_basketball.yaml
│   ├── models/                 # YOLO weights (5class_model.pt, best.pt, …)
│   ├── replays/                # persistent storage — annotated MP4s + per-metric JPEGs
│   │                           # (created at runtime; also holds jobs.json / shot_jobs.json)
│   ├── tests/
│   └── app/
│       ├── main.py             # FastAPI app, CORS, lifespan, logging
│       ├── core/config.py      # pydantic-settings — env-driven config
│       ├── routers/
│       │   ├── video.py        # /video/*  upload + R2 + cancel + TTL
│       │   ├── shot.py         # /shot/*   mirrors video.py + frame breakdown endpoint
│       │   ├── stream.py       # /stream/ws  WebSocket live stream (WIP)
│       │   └── logs.py         # /logs/ws    log stream over WebSocket
│       └── services/
│           ├── inference.py    # YOLO loader, resolves settings.model_filename
│           ├── storage.py      # Cloudflare R2 wrapper (upload / delete)
│           └── shot_analysis/  # split subpackage:
│               ├── pipeline.py # analyse_shot orchestrator (Pass 1 + pose pass + Pass 2)
│               ├── types.py    # dataclasses, TypedDicts, AnalysisCancelled, joint indices
│               ├── pose.py     # pose pass, shooter selection, timing detection
│               ├── metrics.py  # per-metric calc, arc fit, follow-through, pocket consistency
│               └── render.py   # _RenderScale + draw helpers + per-metric annotations + frame extraction
└── frontend/
    └── src/
        ├── App.jsx             # / /upload /shot /live /dashboard /replay /logs
        ├── api/client.js
        ├── components/         # Navbar, VideoSettings, TeamSetup
        └── pages/              # Menu, Upload, ShotFeedback, LiveView, Replay, Dashboard, Logs
```

---

## Cloudflare R2 (optional)

Without R2, processed videos live on the local disk under `backend/replays/`
and get evicted after `VIDEO_TTL_DAYS` (default 7). To make them publicly
streamable from anywhere:

1. Create a free Cloudflare account: <https://dash.cloudflare.com>
2. R2 Object Storage → **Create bucket** (e.g. `hooper-vision`).
3. On the bucket settings page, enable **Public access** (R2.dev subdomain) and copy the public URL (e.g. `https://pub-abc123.r2.dev`).
4. R2 → **Manage R2 API tokens** → Create API token with Object Read & Write on your bucket. Copy the Account ID, Access Key ID, Secret Access Key.
5. Bucket → Settings → CORS policy:
   ```json
   [{"AllowedOrigins":["*"],"AllowedMethods":["GET"],"AllowedHeaders":["*"]}]
   ```
6. Paste those four values into `backend/.env`. The app picks them up automatically — `storage.is_configured()` returns `True` and uploads start happening transparently.

---

## Git

```bash
git config --global user.name  "Your Name"
git config --global user.email "your.email@kent.ac.uk"
```

The repo lives on Kent GitLab; pushes use SSH (see step 1 of Setup).
