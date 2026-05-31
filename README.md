# COMP6030 Group Project — Hooper Vision

Basketball analysis web app powered by YOLOv8 object detection.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python, FastAPI, Uvicorn |
| Computer Vision | YOLOv8 (Ultralytics), OpenCV |
| Frontend | React (Vite) |

---

## Running the app

After completing the setup below, start both servers with a single command from the project root.

**PowerShell (Windows):**
```powershell
.\start.ps1
```

**Git Bash / macOS / Linux:**
```bash
bash start.sh
```

- Backend → `http://localhost:8000`
- Frontend → `http://localhost:5173`

Press `Ctrl+C` to stop both.

> If PowerShell blocks the script, run this once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

---

## Setup

### 1. SSH & clone

Set up SSH for the Kent GitLab if you haven't already:

```bash
ssh-keygen -t ed25519 -C "your-kent-email@kent.ac.uk"
cat ~/.ssh/id_ed25519.pub   # paste this into GitLab → User Settings → SSH Keys
```

Clone the repo:

```bash
git clone git@git.cs.kent.ac.uk:lj327/comp6030-group-project.git
cd comp6030-group-project
```

---

### 2. Backend setup

From the project root:

```powershell
# Windows (PowerShell)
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

The root URL (`http://localhost:8000`) has no page — this is normal for an API.  
Use `http://localhost:8000/health` to verify the server is running, or `http://localhost:8000/docs` for the Swagger UI.

---

### 2.1 .Env file 

Copy backend/.env.example → backend/.env and fill in the values with secrets shared


### 2.2 Backend tests

Backend tests live in `backend/tests/` and use `pytest`.

From `backend/` run:

```powershell
python -m pytest tests/ -q
```

On macOS/Linux:

```bash
python -m pytest tests/ -q
```

This runs the simple backend unit tests for model loading and inference parsing.

#### Backend test coverage

To generate a coverage report for the backend code, run:

```powershell
python -m pytest --cov=app --cov-report=term-missing tests/
```

Or for an HTML report:

```powershell
python -m pytest --cov=app --cov-report=html tests/
```

Then open `backend/htmlcov/index.html` in your browser.

---

### 3. Frontend setup

#### Install Node.js and npm

You'll need Node.js which includes npm.

**Windows:**  
Download and run the installer from [nodejs.org](https://nodejs.org). Choose the **LTS** version.  
Verify the install in a new terminal:
```powershell
node -v
npm -v
```

**macOS:**  
Install via [Homebrew](https://brew.sh):
```bash
brew install node
```

**Linux (Ubuntu/Debian):**
```bash
curl -fsSL https://deb.nodesource.com/setup_lts.x | sudo -E bash -
sudo apt-get install -y nodejs
```


#### Install frontend dependencies

```bash
cd frontend
npm install
```

The app will be available at `http://localhost:5173`.

---

## Project structure

```
comp6030-group-project/
├── backend/
│   ├── app/
│   │   ├── core/          # Config, settings, rate limiter
│   │   ├── models/        # Pydantic schemas
│   │   ├── routers/       # API route handlers
│   │   │   ├── video.py   # Upload + async job processing
│   │   │   └── stream.py  # WebSocket live stream (WIP)
│   │   ├── services/
│   │   │   └── inference.py  # YOLOv8 wrapper
│   │   └── main.py
│   ├── models/            # YOLOv8 weights
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── pages/         # Upload, Dashboard, LiveView
│   │   ├── components/    # Navbar
│   │   └── api/           # Axios client
│   └── package.json
├── start.ps1              # Windows launcher
└── start.sh               # Mac/Linux launcher
```

## Git config

```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@kent.ac.uk"
```

## Cloudflare R2

optional
 Without these, processed videos are stored on local disk (they disappear on every restart).

Setup steps:
1. Create a free Cloudflare account at https://dash.cloudflare.com
2. Go to R2 Object Storage → Create bucket  (e.g. "hooper-vision")
3. On the bucket settings page, enable "Public access" (R2.dev subdomain)
   Copy the public URL shown (e.g. https://pub-abc123.r2.dev)
4. Go to R2 → Manage R2 API tokens → Create API token
   Permissions: Object Read & Write on your bucket
   Copy the Account ID, Access Key ID, and Secret Access Key
5. Configure R2 bucket CORS (only needed if you ever proxy bytes directly;
   In the bucket → Settings → CORS policy, add:
     [{"AllowedOrigins":["*"],"AllowedMethods":["GET"],"AllowedHeaders":["*"]}]
6. Fill in the values below and rename this file to .env
* Already configured, .env shared with team 
