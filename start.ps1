# Start Hooper Vision - works for both local and mobile (same Wi-Fi) access.
# Run from the project root: .\start.ps1

$Root = $PSScriptRoot

# ── Detect local network IP ────────────────────────────────────────────────
$LocalIP = (
    Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.InterfaceAlias -notmatch 'Loopback' -and $_.IPAddress -notmatch '^169\.' } |
    Sort-Object PrefixLength |
    Select-Object -First 1
).IPAddress

if (-not $LocalIP) {
    Write-Error "Could not detect a local network IP. Are you connected to Wi-Fi?"
    exit 1
}

Write-Host ""
Write-Host "  Detected local IP: $LocalIP" -ForegroundColor Cyan
Write-Host ""

# ── Activate Python venv ───────────────────────────────────────────────────
$Venv = "$Root\.venv"
if (-not (Test-Path $Venv)) {
    Write-Error "Python venv not found at .venv"
    Write-Host "Run: python -m venv .venv; .venv\Scripts\Activate.ps1; pip install -r backend\requirements.txt"
    exit 1
}
& "$Venv\Scripts\Activate.ps1"

# ── Check frontend deps ────────────────────────────────────────────────────
if (-not (Test-Path "$Root\frontend\node_modules")) {
    Write-Error "frontend\node_modules not found - run: cd frontend; npm install"
    exit 1
}

# ── Write .env.local so the frontend hits the network backend ─────────────
$EnvFile = "$Root\frontend\.env.local"
"VITE_API_URL=http://${LocalIP}:8000" | Out-File -Encoding utf8 -FilePath $EnvFile
Write-Host "  Wrote frontend/.env.local  (VITE_API_URL=http://${LocalIP}:8000)" -ForegroundColor DarkGray

# ── Print access info ──────────────────────────────────────────────────────
Write-Host ""
Write-Host "  ┌──────────────────────────────────────────────────────┐" -ForegroundColor Green
Write-Host "  │  Local (this machine):                               │" -ForegroundColor Green
Write-Host "  │    http://localhost:5173                             │" -ForegroundColor Cyan
Write-Host "  │                                                      │" -ForegroundColor Green
Write-Host "  │  Mobile / other devices (same Wi-Fi):               │" -ForegroundColor Green
Write-Host "  │    http://${LocalIP}:5173                   " -ForegroundColor Yellow
Write-Host "  └──────────────────────────────────────────────────────┘" -ForegroundColor Green
Write-Host ""
Write-Host "  Press Ctrl+C to stop." -ForegroundColor DarkGray
Write-Host ""

# ── Launch backend (0.0.0.0 accepts connections from all interfaces) ───────
$Backend = Start-Process -NoNewWindow -PassThru -FilePath "cmd.exe" `
    -ArgumentList "/c uvicorn app.main:app --reload --host 0.0.0.0 --port 8000" `
    -WorkingDirectory "$Root\backend"

# ── Launch frontend (--host binds Vite to all interfaces) ─────────────────
$Frontend = Start-Process -NoNewWindow -PassThru -FilePath "cmd.exe" `
    -ArgumentList "/c npm run dev -- --host" `
    -WorkingDirectory "$Root\frontend"

try {
    while (-not $Backend.HasExited -and -not $Frontend.HasExited) {
        Start-Sleep -Milliseconds 300
    }
} finally {
    Write-Host "`nStopping servers..."
    taskkill /F /T /PID $Backend.Id  2>$null | Out-Null
    taskkill /F /T /PID $Frontend.Id 2>$null | Out-Null

    if (Test-Path $EnvFile) {
        Remove-Item $EnvFile
        Write-Host "Removed frontend/.env.local" -ForegroundColor DarkGray
    }

    Write-Host "Done."
}
