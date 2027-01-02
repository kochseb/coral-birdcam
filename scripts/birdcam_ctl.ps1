param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $ControllerArguments
)

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $python = Join-Path $root '.venv-tpu\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $python)) { $python = 'python' }
& $python (Join-Path $PSScriptRoot 'birdcam_ctl.py') @ControllerArguments
exit $LASTEXITCODE
