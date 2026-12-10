<#!
.SYNOPSIS
Creates the project-local Python environment and installs declared packages.
#>
[CmdletBinding()]
param()

$projectRoot = Split-Path -Parent $PSScriptRoot
$venvPath = Join-Path $projectRoot ".venv"
$venvPython = Join-Path $venvPath "Scripts\\python.exe"

if (-not (Test-Path -LiteralPath $venvPython)) {
    # Inherit machine-wide packages, but not user-site packages. This avoids
    # duplicate Torch DLLs in user profiles while preventing a second large
    # Torch wheel installation when the system copy already satisfies requirements.
    python -m venv --system-site-packages $venvPath
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $venvPython -m pip install -r (Join-Path $projectRoot "requirements.txt")
exit $LASTEXITCODE
