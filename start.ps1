# Start Hooper Vision — backend + frontend in one command.
# Run from the project root: .\start.ps1

$Root = $PSScriptRoot

# ── Detect LAN IP (fall back to localhost — mobile access just won't work) ──
$LocalIP = (
    Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object {
        $_.IPAddress -notmatch '^(127\.|169\.254\.)' -and
        $_.InterfaceAlias -notmatch 'Loopback|Hyper-V|vEthernet|WSL|Tailscale|VPN|Tunnel|Bluetooth|isatap'
    } |
    Sort-Object PrefixLength |
    Select-Object -First 1
).IPAddress

if (-not $LocalIP) {
    Write-Warning "Could not detect a LAN IP — starting in localhost-only mode."
    $LocalIP = 'localhost'
}

# ── Check prerequisites ────────────────────────────────────────────────────────
$Python = "$Root\.venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host ""
    Write-Host "  ERROR: .venv not found (expected: $Python)" -ForegroundColor Red
    Write-Host "  Run these commands first:" -ForegroundColor Yellow
    Write-Host "    python -m venv .venv" -ForegroundColor Cyan
    Write-Host "    .\.venv\Scripts\Activate.ps1" -ForegroundColor Cyan
    Write-Host "    pip install -r backend\requirements.txt" -ForegroundColor Cyan
    Write-Host ""
    exit 1
}

if (-not (Test-Path "$Root\frontend\node_modules")) {
    Write-Host ""
    Write-Host "  ERROR: frontend\node_modules not found." -ForegroundColor Red
    Write-Host "  Run:  cd frontend; npm install" -ForegroundColor Yellow
    Write-Host ""
    exit 1
}

# ── Write .env.local so the frontend hits the right backend ───────────────────
$EnvFile = "$Root\frontend\.env.local"
"VITE_API_URL=http://${LocalIP}:8000" | Out-File -Encoding utf8 -FilePath $EnvFile

# ── Print access URLs ──────────────────────────────────────────────────────────
Write-Host ""
Write-Host "  Local:   http://localhost:5173" -ForegroundColor Green
Write-Host "  Mobile:  http://${LocalIP}:5173" -ForegroundColor Yellow
Write-Host "  API:     http://localhost:8000/docs" -ForegroundColor DarkGray
Write-Host ""
Write-Host "  Press Ctrl+C to stop." -ForegroundColor DarkGray
Write-Host ""

# ── Launch backend (venv python used directly — no PATH dependency) ───────────
$Backend = Start-Process -NoNewWindow -PassThru `
    -FilePath $Python `
    -ArgumentList "-m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000" `
    -WorkingDirectory "$Root\backend"

# ── Launch frontend ────────────────────────────────────────────────────────────
# npm on Windows is npm.cmd — find it, or fall back to cmd.exe /c npm.
$NpmPath = "$env:APPDATA\npm\npm.cmd"
if (-not (Test-Path $NpmPath)) {
    $NpmPath = (Get-Command npm -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source)
}
if (-not $NpmPath) {
    Write-Host "  ERROR: npm not found on PATH." -ForegroundColor Red
    exit 1
}

$Frontend = Start-Process -NoNewWindow -PassThru `
    -FilePath $NpmPath `
    -ArgumentList "run dev -- --host" `
    -WorkingDirectory "$Root\frontend"

# ── Wait until one exits (crash), then clean up both ─────────────────────────
try {
    while (-not $Backend.HasExited -and -not $Frontend.HasExited) {
        Start-Sleep -Milliseconds 300
    }
    # If we reach here a process crashed — report which one
    if ($Backend.HasExited -and $Backend.ExitCode -ne 0) {
        Write-Host "`n  Backend exited with code $($Backend.ExitCode)." -ForegroundColor Red
    }
    if ($Frontend.HasExited -and $Frontend.ExitCode -ne 0) {
        Write-Host "`n  Frontend exited with code $($Frontend.ExitCode)." -ForegroundColor Red
    }
} finally {
    Write-Host "`nStopping servers..." -ForegroundColor DarkGray

    if ($null -ne $Backend) {
        try { taskkill /F /T /PID $Backend.Id 2>$null | Out-Null } catch {}
    }
    if ($null -ne $Frontend) {
        try { taskkill /F /T /PID $Frontend.Id 2>$null | Out-Null } catch {}
    }

    if (Test-Path $EnvFile) {
        Remove-Item $EnvFile -Force -ErrorAction SilentlyContinue
        Write-Host "Removed frontend/.env.local" -ForegroundColor DarkGray
    }

    Write-Host "Done." -ForegroundColor DarkGray
}
