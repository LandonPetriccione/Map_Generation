<#!
.SYNOPSIS
Runs a Python command using the project-local virtual environment.

.EXAMPLE
.\scripts\run.ps1 scripts\train_vae.py --help
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)]
    [string[]]$PythonArguments
)

$projectRoot = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $projectRoot ".venv\\Scripts\\python.exe"
if (-not (Test-Path -LiteralPath $venvPython)) {
    Write-Error "Project environment missing. Run .\scripts\setup_env.ps1 first."
    exit 1
}

& $venvPython @PythonArguments
exit $LASTEXITCODE
