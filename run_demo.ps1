# Start the offline sentiment demo (Gradio) on http://127.0.0.1:7860
# Usage: powershell -NoProfile -ExecutionPolicy Bypass -File .\run_demo.ps1
# Everything runs offline; Ctrl+C in this window stops the server.

$ErrorActionPreference = "Stop"

$here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $here

$py = $env:SENTIMENT_PYTHON
if (-not $py) { $py = "E:\mlenv\python311\python.exe" }
if (-not (Test-Path -LiteralPath $py)) { $py = "python" }
if (-not (Get-Command $py -ErrorAction SilentlyContinue)) {
    Write-Host "[demo] python not found; install Python 3.11 and run: pip install -r requirements.txt"
    exit 1
}

if (-not (Test-Path -LiteralPath ".\app.py")) {
    Write-Host "[demo] app.py not found in $here"
    exit 1
}

$need = @(
    ".\weights\sentiment_bilstm.pt",
    ".\weights\sentiment_bilstm_attn.pt"
)
foreach ($p in $need) {
    if (-not (Test-Path -LiteralPath $p)) {
        Write-Host "[demo] missing model file: $p"
        exit 1
    }
}

Write-Host "[demo] starting offline demo (inference on CPU is enough; no network needed)"
Write-Host "[demo] open: http://127.0.0.1:7860"
Write-Host "[demo] stop: Ctrl+C"
Write-Host "[demo] if 7860 is busy the app picks the next free port and prints it"
& $py app.py --host 127.0.0.1 --port 7860
$code = $LASTEXITCODE
Write-Host "[demo] server exited with code $code"
exit $code