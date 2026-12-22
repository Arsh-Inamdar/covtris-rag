$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (Get-Command py -ErrorAction SilentlyContinue) {
    & py -3 -m src.launcher @args
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    & python -m src.launcher @args
} else {
    Write-Error "Install Python 3.10 or newer, then run setup again."
}
exit $LASTEXITCODE
