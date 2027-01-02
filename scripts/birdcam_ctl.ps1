# Forward all arguments, including quoted paths and URLs, without requiring activation.
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $python = Join-Path $root '.venv-tpu\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
& $python (Join-Path $PSScriptRoot 'birdcam_ctl.py') @args
exit $LASTEXITCODE
