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

After completing the setup below, start both servers with a single command from the project root:

```bash
bash start.sh
```

- Backend → `http://localhost:8000`
- Frontend → `http://localhost:5173`

Press `Ctrl+C` to stop both.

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

```bash
cd backend

# Create and activate a virtual environment
python -m venv .venv

# Windows
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start the server
uvicorn app.main:app --reload
```

The API will be available at `http://localhost:8000`.  
Swagger docs: `http://localhost:8000/docs`

---

### 4. Frontend setup

Open a **new terminal** (keep the backend running):

```bash
cd frontend
npm install
npm run dev
```

The app will be available at `http://localhost:5173`.

---

## Project structure

```
comp6030-group-project/
├── backend/
│   ├── app/
│   │   ├── core/          # Config / settings
│   │   ├── models/        # Pydantic schemas
│   │   ├── routers/       # API route handlers
│   │   │   ├── video.py   # Upload + async job processing
│   │   │   └── stream.py  # WebSocket live stream (WIP)
│   │   ├── services/
│   │   │   └── inference.py  # YOLOv8 wrapper
│   │   └── main.py
│   ├── models/            # Place best.pt here (not in git)
│   ├── requirements.txt
│   └── .env.example
└── frontend/
    ├── src/
    │   ├── pages/         # Upload, Dashboard, LiveView
    │   ├── components/    # Navbar
    │   └── api/           # Axios client
    └── package.json
```

## Git config

```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@kent.ac.uk"
```
