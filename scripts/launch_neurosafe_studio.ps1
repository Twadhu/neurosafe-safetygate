[CmdletBinding()]
param(
    [string]$RepoRoot = (Split-Path -Parent $PSScriptRoot),
    [string]$Distro = "Ubuntu-24.04",
    [switch]$Wait
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = [System.IO.Path]::GetFullPath($RepoRoot)
$SettingsPath = Join-Path $RepoRoot ".neurosafe-studio\settings.json"
if (Test-Path -LiteralPath $SettingsPath -PathType Leaf) {
    try {
        $Settings = Get-Content -LiteralPath $SettingsPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not $PSBoundParameters.ContainsKey("RepoRoot") -and $Settings.repoRoot) {
            $RepoRoot = [System.IO.Path]::GetFullPath([string]$Settings.repoRoot)
        }
        if (-not $PSBoundParameters.ContainsKey("Distro") -and $Settings.distro) {
            $Distro = [string]$Settings.distro
        }
    }
    catch {
        throw "Cannot read local NeuroSafe Studio settings at $SettingsPath : $($_.Exception.Message)"
    }
}

$Pythonw = Join-Path $RepoRoot ".venv-studio\Scripts\pythonw.exe"
if (-not (Test-Path -LiteralPath $Pythonw -PathType Leaf)) {
    throw "NeuroSafe Studio is not installed at $RepoRoot. Run scripts\install_neurosafe_studio.ps1 first."
}
if ([string]::IsNullOrWhiteSpace($Distro)) {
    throw "The WSL distribution name cannot be empty."
}

function ConvertTo-QuotedArgument {
    param([AllowEmptyString()][string]$Value)
    $Escaped = [regex]::Replace($Value, '(\\*)"', '$1$1\"')
    $Escaped = [regex]::Replace($Escaped, '(\\+)$', '$1$1')
    return '"' + $Escaped + '"'
}

# The module CLI contract is: --repo PATH --distro WSL_DISTRIBUTION.
$AppArguments = @("-m", "neurosafe_studio", "--repo", $RepoRoot, "--distro", $Distro)
$ArgumentString = ($AppArguments | ForEach-Object { ConvertTo-QuotedArgument $_ }) -join " "

# Environment values are process-local and provide the same context to child helpers.
$env:NEUROSAFE_REPO_ROOT = $RepoRoot
$env:NEUROSAFE_WSL_DISTRO = $Distro
try {
    $Process = Start-Process -FilePath $Pythonw -ArgumentList $ArgumentString `
        -WorkingDirectory $RepoRoot -PassThru
    if ($Wait) {
        $Process.WaitForExit()
        exit $Process.ExitCode
    }
}
catch {
    throw "Failed to launch NeuroSafe Studio with pythonw: $($_.Exception.Message)"
}
