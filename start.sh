#!/usr/bin/env bash
# Start Hooper Vision — backend + frontend in one command.
# Run from the project root: bash start.sh

ROOT="$(cd "$(dirname "$0")" && pwd)"

# ── Resolve venv python (Windows Git Bash uses Scripts/, Unix uses bin/) ──────
if [ -f "$ROOT/.venv/Scripts/python.exe" ]; then
    PYTHON="$ROOT/.venv/Scripts/python.exe"
elif [ -f "$ROOT/.venv/bin/python" ]; then
    PYTHON="$ROOT/.venv/bin/python"
else
    echo ""
    echo "  ERROR: .venv not found."
    echo "  Run these commands first:"
    echo "    python3 -m venv .venv"
    echo "    source .venv/bin/activate"
    echo "    pip install -r backend/requirements.txt"
    echo ""
    exit 1
fi

if [ ! -d "$ROOT/frontend/node_modules" ]; then
    echo ""
    echo "  ERROR: frontend/node_modules not found."
    echo "  Run:  cd frontend && npm install"
    echo ""
    exit 1
fi

# ── Detect LAN IP (fall back to localhost quietly) ───────────────────────────
LOCAL_IP=""

# Linux
if [ -z "$LOCAL_IP" ] && command -v ip &>/dev/null; then
    LOCAL_IP=$(ip route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1); exit}}')
fi

# macOS
if [ -z "$LOCAL_IP" ] && command -v ipconfig &>/dev/null && [ "$(uname)" = "Darwin" ]; then
    LOCAL_IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null)
fi

# Windows Git Bash / MSYS2
if [ -z "$LOCAL_IP" ] && command -v ipconfig.exe &>/dev/null; then
    LOCAL_IP=$(ipconfig.exe 2>/dev/null | awk '/IPv4/ {gsub(/\r/,""); ip=$NF} END{print ip}')
fi

if [ -z "$LOCAL_IP" ] || [ "$LOCAL_IP" = "localhost" ]; then
    echo "  WARNING: Could not detect LAN IP — starting in localhost-only mode."
    LOCAL_IP="localhost"
fi

# ── Write .env.local ──────────────────────────────────────────────────────────
ENV_FILE="$ROOT/frontend/.env.local"
echo "VITE_API_URL=http://${LOCAL_IP}:8000" > "$ENV_FILE"

# ── Print access URLs ─────────────────────────────────────────────────────────
echo ""
echo "  Local:   http://localhost:5173"
echo "  Mobile:  http://${LOCAL_IP}:5173"
echo "  API:     http://localhost:8000/docs"
echo ""
echo "  Press Ctrl+C to stop."
echo ""

# ── Clean up on exit ──────────────────────────────────────────────────────────
cleanup() {
    echo ""
    echo "Stopping servers..."
    # Kill the whole process group so uvicorn's --reload workers also die
    if [ -n "$BACKEND_PID" ] && kill -0 "$BACKEND_PID" 2>/dev/null; then
        kill -TERM "$BACKEND_PID" 2>/dev/null
    fi
    if [ -n "$FRONTEND_PID" ] && kill -0 "$FRONTEND_PID" 2>/dev/null; then
        kill -TERM "$FRONTEND_PID" 2>/dev/null
    fi
    # Give them a moment, then force-kill
    sleep 1
    kill -KILL "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null
    if [ -f "$ENV_FILE" ]; then
        rm -f "$ENV_FILE"
        echo "Removed frontend/.env.local"
    fi
    echo "Done."
    exit 0
}

trap cleanup INT TERM EXIT

# ── Launch backend ─────────────────────────────────────────────────────────────
# Run in a subshell so cd doesn't affect the parent shell's working directory.
( cd "$ROOT/backend" && "$PYTHON" -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000 ) &
BACKEND_PID=$!

# ── Launch frontend ────────────────────────────────────────────────────────────
( cd "$ROOT/frontend" && npm run dev -- --host ) &
FRONTEND_PID=$!

# ── Wait — exits when either process dies ─────────────────────────────────────
wait -n "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || wait "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null
