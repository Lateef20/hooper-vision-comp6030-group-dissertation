#!/usr/bin/env bash
# Start the Hooper Vision backend and frontend with a single command.
# Run from the project root: bash start.sh

set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"

# ── Activate Python venv ───────────────────────────────────────────────────
VENV="$ROOT/backend/.venv"
if [ ! -d "$VENV" ]; then
  echo "ERROR: Python venv not found at backend/.venv"
  echo "Run: cd backend && python -m venv .venv && pip install -r requirements.txt"
  exit 1
fi

if [ -f "$VENV/Scripts/activate" ]; then
  # Windows (Git Bash / MSYS2)
  source "$VENV/Scripts/activate"
else
  # macOS / Linux
  source "$VENV/bin/activate"
fi

# ── Check frontend deps ────────────────────────────────────────────────────
if [ ! -d "$ROOT/frontend/node_modules" ]; then
  echo "ERROR: frontend/node_modules not found."
  echo "Run: cd frontend && npm install"
  exit 1
fi

# ── Check model weights ────────────────────────────────────────────────────
if [ ! -f "$ROOT/backend/models/best.pt" ]; then
  echo "WARNING: backend/models/best.pt not found."
  echo "Download it from the shared Google Drive link and place it at backend/models/best.pt"
  echo ""
fi

# ── Launch both servers ────────────────────────────────────────────────────
echo "Starting backend  →  http://localhost:8000"
echo "Starting frontend →  http://localhost:5173"
echo "Press Ctrl+C to stop both."
echo ""

cd "$ROOT/backend" && uvicorn app.main:app --reload &
BACKEND_PID=$!

cd "$ROOT/frontend" && npm run dev &
FRONTEND_PID=$!

# On Ctrl+C, kill both
trap "echo ''; echo 'Shutting down...'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null" EXIT INT TERM

wait
