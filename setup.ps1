$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if ((Get-Command python -ErrorAction SilentlyContinue) -and
    (& python -c "import sys; print(int(sys.version_info >= (3, 10)))" 2>$null) -eq "1") {
    & python -m src.launcher @args
} elseif ((Get-Command py -ErrorAction SilentlyContinue) -and
          (& py -3 -c "import sys; print(int(sys.version_info >= (3, 10)))" 2>$null) -eq "1") {
    & py -3 -m src.launcher @args
} else {
    Write-Error "Install Python 3.10 or newer, then run setup again."
}
exit $LASTEXITCODE
