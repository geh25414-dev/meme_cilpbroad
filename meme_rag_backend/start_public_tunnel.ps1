$ErrorActionPreference = "Stop"
$BackendDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $BackendDir
$CloudflaredExe = "C:\Program Files (x86)\cloudflared\cloudflared.exe"

if (-not (Test-Path $CloudflaredExe)) {
    $cmd = Get-Command cloudflared -ErrorAction SilentlyContinue
    if ($cmd) {
        $CloudflaredExe = $cmd.Source
    } else {
        Write-Host "[錯誤] 找不到 cloudflared.exe，請先安裝 Cloudflare Tunnel。" -ForegroundColor Red
        exit 1
    }
}

Write-Host "[1/2] 檢查本地 MemeRAG 後端 (127.0.0.1:8000)..." -ForegroundColor Cyan
$backendRunning = $false
try {
    $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 2 -UseBasicParsing
    if ($resp.StatusCode -eq 200) { $backendRunning = $true }
} catch {}

if (-not $backendRunning) {
    Write-Host "  -> 尚未啟動，正在啟動 python meme_rag_backend/main.py ..." -ForegroundColor Yellow
    Start-Process -FilePath "python" -ArgumentList "meme_rag_backend/main.py" -WorkingDirectory $RootDir
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 1
        try {
            $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8000/api/health" -TimeoutSec 2 -UseBasicParsing
            if ($resp.StatusCode -eq 200) {
                $backendRunning = $true
                break
            }
        } catch {}
    }
}

if (-not $backendRunning) {
    Write-Host "[錯誤] 後端啟動超時，請手動檢查 python meme_rag_backend/main.py" -ForegroundColor Red
    exit 1
}
Write-Host "  -> 後端已就緒！" -ForegroundColor Green

Write-Host "[2/2] 啟動 Cloudflare Quick Tunnel (http://127.0.0.1:8000)..." -ForegroundColor Cyan
Write-Host "請複製下方出現的 https://xxxx.trycloudflare.com 網址給朋友貼進軟體設定頁：" -ForegroundColor Yellow
& $CloudflaredExe tunnel --url http://127.0.0.1:8000
