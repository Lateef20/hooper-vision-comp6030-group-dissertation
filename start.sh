#!/usr/bin/env bash
# Start Hooper Vision - works for both local and mobile (same Wi-Fi) access.
# Run from the project root: bash start.sh

set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"

# ── Detect local network IP ────────────────────────────────────────────────
if command -v ip &>/dev/null; then
  # Linux
  LOCAL_IP=$(ip route get 1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") print $(i+1); exit}')
elif command -v ipconfig &>/dev/null; then
  # Windows (Git Bash / MSYS2)
  LOCAL_IP=$(ipconfig | awk '/IPv4/ {gsub(/\r/,""); print $NF; exit}')
else
  # macOS
  LOCAL_IP=$(ifconfig | awk '/inet / && !/127\.0\.0\.1/ {print $2; exit}')
fi

if [ -z "$LOCAL_IP" ]; then
  echo "WARNING: Could not detect local network IP -- mobile access may not work."
  LOCAL_IP="localhost"
fi

echo ""
echo "  Detected local IP: $LOCAL_IP"
echo ""

# ── Activate Python venv ───────────────────────────────────────────────────
VENV="$ROOT/.venv"
if [ ! -d "$VENV" ]; then
  echo "ERROR: Python venv not found at .venv"
  echo "Run: python -m venv .venv && source .venv/bin/activate && pip install -r backend/requirements.txt"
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

# ── Write .env.local so the frontend hits the network backend ─────────────
ENV_FILE="$ROOT/frontend/.env.local"
echo "VITE_API_URL=http://${LOCAL_IP}:8000" > "$ENV_FILE"
echo "  Wrote frontend/.env.local  (VITE_API_URL=http://${LOCAL_IP}:8000)"

# ── Print access info ──────────────────────────────────────────────────────
echo ""
echo "  +------------------------------------------------------+"
echo "  |  Local (this machine):                               |"
echo "  |    http://localhost:5173                             |"
echo "  |                                                      |"
echo "  |  Mobile / other devices (same Wi-Fi):               |"
echo "  |    http://${LOCAL_IP}:5173"
echo "  +------------------------------------------------------+"
echo ""
echo "  Press Ctrl+C to stop."
echo ""

# ── Launch backend (0.0.0.0 accepts connections from all interfaces) ───────
cd "$ROOT/backend" && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000 &
BACKEND_PID=$!

# ── Launch frontend (--host binds Vite to all interfaces) ─────────────────
cd "$ROOT/frontend" && npm run dev -- --host &
FRONTEND_PID=$!

# ── Clean up on exit ───────────────────────────────────────────────────────
cleanup() {
  echo ""
  echo "Stopping servers..."
  kill "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true
  if [ -f "$ENV_FILE" ]; then
    rm "$ENV_FILE"
    echo "Removed frontend/.env.local"
  fi
  echo "Done."
}

trap cleanup EXIT INT TERM

wait
