# HoopsAI — Hooper Vision

**COMP6030 Final Year Group Project — University of Kent**  
Team: Samuel · Tobi · Lateef · Calvin

AI-powered basketball analysis. Upload a clip (or stream a webcam) and the backend detects every ball, player, basket, and shooting motion, tracks teams across the whole game, fits a trajectory to each shot, runs full-frame pose estimation, and returns a frame-by-frame breakdown of release mechanics, timing, drift, ball spin, and more.

---

## What's in Hooper Vision

| Page          | Route        | What it does |
|---------------|--------------|--------------|
| Menu          | `/`          | Landing page with links to each feature |
| Upload        | `/upload`    | Drop in a clip, YOLO + tracking, annotated MP4, optional team scoring |
| Shot Feedback | `/shot`      | Multi-shot biomechanics: arc, release angle, elbow, knee bend, follow-through, drift, ball spin, head stability, pocket consistency |
| Live View     | `/live`      | WebSocket camera stream (work-in-progress) |
| Dashboard     | `/dashboard` | Stats overview (stub) |
| Replay        | `/replay`    | Re-play any annotated clip the server still holds |
| Logs          | `/logs`      | Live server-log stream over WebSocket |

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| **Python 3.10 (exactly)** | TensorFlow 2.19 drives this constraint — it does not support 3.11+ on Windows with the CUDA stack used here. Use 3.10.x. |
| **CUDA GPU** | PyTorch is installed with CUDA 12.8. An NVIDIA GPU with CUDA support is expected. See [CPU-only](#cpu-only-machines) if you don't have one. |
| **Node.js 20 LTS or later** | Must be installed system-wide. Download from [nodejs.org](https://nodejs.org). Installs `npm` alongside it. |
| **Git** with SSH access to Kent GitLab | See step 1 |

---

## Install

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

---

### 2. Python virtual environment

Create the venv at the **project root** (not inside `backend/`):

Make sure `python --version` (or `python3 --version`) reports **3.10.x** before running this. If you have multiple Python versions installed, use the explicit path (e.g. `py -3.10 -m venv .venv` on Windows).

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**macOS / Linux / Git Bash:**
```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

---

### 3. Install Python dependencies

```powershell
pip install -r backend\requirements.txt   # Windows
```
```bash
pip install -r backend/requirements.txt   # macOS / Linux
```

This installs PyTorch with **CUDA 12.8** support via PyPI's `cu128` index (declared in `requirements.txt`). Expect ~3 GB of downloads on a fresh machine.

The first time the app processes a shot-feedback video it will also auto-download `yolov8l-pose.pt` (~220 MB) from Ultralytics. This only happens once and is cached in `.venv`.

#### CPU-only machines

Replace the two `torch` / `torchvision` lines in `requirements.txt` with the CPU wheels before running `pip install`:

```
torch==2.11.0
torchvision==0.26.0
```

Performance will be significantly slower but the app will function.

---

### 4. Environment file

```powershell
copy backend\.env.example backend\.env   # Windows
```
```bash
cp backend/.env.example backend/.env     # macOS / Linux
```

The app runs without filling in anything — R2 keys are optional and the defaults are fine for local dev. Fill in R2 credentials only if you want processed videos to be stored in Cloudflare (see [Cloudflare R2](#cloudflare-r2-optional)).

---

### 5. Frontend

```bash
cd frontend
npm install
```

---

### 6. Start the app

From the **project root** with the venv active:

**Windows (PowerShell):**
```powershell
.\start.ps1
```

**macOS / Linux / Git Bash:**
```bash
bash start.sh
```

The launcher:
- Detects your local network IP and writes `frontend/.env.local` so the frontend can reach the backend from a phone on the same Wi-Fi
- Starts Uvicorn on `0.0.0.0:8000`
- Starts Vite on `0.0.0.0:5173`
- Cleans up both processes and the env file on `Ctrl+C`

| Access | URL |
|--------|-----|
| Local browser | `http://localhost:5173` |
| Mobile (same Wi-Fi) | `http://<your-LAN-IP>:5173` — printed in the terminal |
| Backend API docs | `http://localhost:8000/docs` |
| Health check | `http://localhost:8000/health` |

To start servers separately:

```powershell
# backend
cd backend; uvicorn app.main:app --reload --port 8000

# frontend (separate terminal, venv not needed)
cd frontend; npm run dev
```

---

## Models

Model weights live in `backend/models/` and are committed to the repo — they're present after a normal `git clone`. Nothing extra to download except the pose model (auto-fetched on first use).

| File | Used for |
|------|----------|
| `5class_model.pt` | Main upload pipeline + shot analysis (ACTIVE) |
| `best.pt` | Live webcam WebSocket stream |
| `yolov8l-pose.pt` | Pose estimation — auto-downloaded from Ultralytics on first use |

To switch the active model without a code change, set `MODEL_FILENAME` in `backend/.env`.

---

## Backend tests

Tests live in `backend/tests/` and use `pytest`. Run from the project root with the venv active:

```bash
python -m pytest backend/tests/ -q
```

With coverage:

```bash
python -m pytest backend/tests/ --cov=app --cov-report=term-missing
python -m pytest backend/tests/ --cov=app --cov-report=html   # → backend/htmlcov/index.html
```

---

## Cloudflare R2 (optional)

Without R2, processed videos are stored under `backend/replays/` and evicted after `VIDEO_TTL_DAYS` (default 7 days). To serve them from anywhere:

1. Create a free Cloudflare account: <https://dash.cloudflare.com>
2. R2 Object Storage → **Create bucket** (e.g. `hooper-vision`)
3. Bucket settings → enable **Public access** (R2.dev subdomain) — copy the public URL
4. R2 → **Manage R2 API tokens** → create token with Object Read & Write — copy Account ID, Access Key ID, Secret Access Key
5. Bucket → Settings → CORS policy:
   ```json
   [{"AllowedOrigins":["*"],"AllowedMethods":["GET"],"AllowedHeaders":["*"]}]
   ```
6. Paste the four values into `backend/.env` — the app picks them up automatically

---

## Troubleshooting

**`pip install` fails with TensorFlow errors or "no matching distribution"**
You are likely not on Python 3.10. TensorFlow 2.19 does not support 3.11+ on Windows with this CUDA stack. Run `python --version` and switch to 3.10.x.

**CUDA out-of-memory on a low-VRAM GPU**  
Shot-feedback runs a pose pass over the whole clip. On a 4 GB GPU, reduce the clip length or switch to the CPU-only torch wheels.

**`start.ps1` exits immediately / can't detect IP**  
Ensure you're connected to a network. Run `Get-NetIPAddress -AddressFamily IPv4` to check. You can also start the two servers manually (see above).

**Frontend can't reach backend on mobile**  
`start.ps1` / `start.sh` writes `frontend/.env.local` with your LAN IP. If you started servers manually, create that file yourself:
```
VITE_API_URL=http://<your-LAN-IP>:8000
```

---

## Git

```bash
git config --global user.name  "Your Name"
git config --global user.email "your.email@kent.ac.uk"
```
