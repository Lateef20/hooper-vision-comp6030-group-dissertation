# Start the Hooper Vision backend and frontend with a single command.
# Run from the project root: .\start.ps1

$Root = $PSScriptRoot

# ── Activate Python venv ───────────────────────────────────────────────────
$Venv = "$Root\.venv"
if (-not (Test-Path $Venv)) {
    Write-Error "ERROR: Python venv not found at .venv"
    Write-Host "Run: python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r backend\requirements.txt"
    exit 1
}

& "$Venv\Scripts\Activate.ps1"

# ── Check frontend deps ────────────────────────────────────────────────────
if (-not (Test-Path "$Root\frontend\node_modules")) {
    Write-Error "ERROR: frontend\node_modules not found."
    Write-Host "Run: cd frontend; npm install"
    exit 1
}

# ── Check model weights ────────────────────────────────────────────────────
if (-not (Test-Path "$Root\backend\models\player_and_ball_detector.pt")) {
    Write-Warning "backend\models\player_and_ball_detector.pt not found. The server may fail to start."
    Write-Host ""
}

# ── Launch both servers ────────────────────────────────────────────────────
Write-Host "Starting backend  ->  http://localhost:8000"
Write-Host "Starting frontend ->  http://localhost:5173"
Write-Host "Press Ctrl+C to stop both."
Write-Host ""

$Backend = Start-Process -NoNewWindow -PassThru -FilePath "cmd.exe" -ArgumentList "/c uvicorn app.main:app --reload" -WorkingDirectory "$Root\backend"
$Frontend = Start-Process -NoNewWindow -PassThru -FilePath "cmd.exe" -ArgumentList "/c npm run dev" -WorkingDirectory "$Root\frontend"

try {
    # Poll instead of Wait-Process: Start-Sleep is reliably interrupted by Ctrl+C,
    # whereas Wait-Process blocks on a Win32 handle and misses the signal ~50% of
    # the time. Also exit early if one process crashes so the other gets cleaned up.
    while (-not $Backend.HasExited -and -not $Frontend.HasExited) {
        Start-Sleep -Milliseconds 300
    }
} finally {
    Write-Host "`nStopping servers..."
    # /F = force, /T = kill entire process tree (catches uvicorn workers, vite, etc.)
    # Without /T, Stop-Process only kills cmd.exe and leaves python/node as orphans.
    taskkill /F /T /PID $Backend.Id  2>$null | Out-Null
    taskkill /F /T /PID $Frontend.Id 2>$null | Out-Null
    Write-Host "Done."
}
