param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "Starting NeuraHack Command Server on 0.0.0.0:$Port ..." -ForegroundColor Cyan
$env:PYTHONUNBUFFERED = "1"
$serverProc = Start-Process -FilePath "python" `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "$Port", "--proxy-headers" `
    -WorkingDirectory $ProjectRoot `
    -PassThru

Start-Sleep -Seconds 2

$lanIp = (Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
    Select-Object -First 1 -ExpandProperty IPAddress)

Write-Host ""
Write-Host "Local URL : http://127.0.0.1:$Port" -ForegroundColor Green
if ($lanIp) {
    Write-Host "Wi-Fi/LAN : http://${lanIp}:$Port" -ForegroundColor Green
}
Write-Host ""

try {
    if (Get-Command cloudflared -ErrorAction SilentlyContinue) {
        Write-Host "Opening Cloudflare Quick Tunnel (copy the https://*.trycloudflare.com link below)..." -ForegroundColor Yellow
        cloudflared tunnel --url "http://127.0.0.1:$Port"
    }
    elseif (Get-Command ssh -ErrorAction SilentlyContinue) {
        Write-Host "Opening free SSH tunnel via localhost.run (copy the https://*.lhr.life link below)..." -ForegroundColor Yellow
        ssh -o StrictHostKeyChecking=no -R "80:127.0.0.1:$Port" nokey@localhost.run
    }
    elseif (Get-Command npx -ErrorAction SilentlyContinue) {
        Write-Host "Opening LocalTunnel (copy the https://*.loca.lt link below)..." -ForegroundColor Yellow
        npx --yes localtunnel --port $Port
    }
    else {
        Write-Host "No tunnel tool found. Server stays running on 0.0.0.0:$Port until you close this window." -ForegroundColor Yellow
        Wait-Process -Id $serverProc.Id
    }
}
finally {
    if ($serverProc -and -not $serverProc.HasExited) {
        Stop-Process -Id $serverProc.Id -Force
    }
}
