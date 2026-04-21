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
    Wait-Process -Id $Backend.Id, $Frontend.Id
} finally {
    Stop-Process -Id $Backend.Id, $Frontend.Id -ErrorAction SilentlyContinue
}
