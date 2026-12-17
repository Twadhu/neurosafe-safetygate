[CmdletBinding()]
param(
    [string]$PythonPath,
    [switch]$InstallBuildDependencies
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
if (-not $PythonPath) {
    $PythonPath = Join-Path $RepoRoot ".venv-studio\Scripts\python.exe"
}
elseif (-not [System.IO.Path]::IsPathRooted($PythonPath)) {
    $PythonPath = [System.IO.Path]::GetFullPath((Join-Path (Get-Location) $PythonPath))
}
$SpecPath = Join-Path $RepoRoot "packaging\neurosafe_studio.spec"
$DistPath = Join-Path $RepoRoot "packaging\dist"
$WorkPath = Join-Path $RepoRoot "packaging\build"
$OutputExe = Join-Path $DistPath "NeuroSafe Studio.exe"

foreach ($RequiredPath in @($PythonPath, $SpecPath)) {
    if (-not (Test-Path -LiteralPath $RequiredPath -PathType Leaf)) {
        throw "Required build file is missing: $RequiredPath"
    }
}
& $PythonPath -c "import sys; assert sys.version_info.major == 3 and sys.version_info.minor in (11, 12); import neurosafe_studio"
if ($LASTEXITCODE -ne 0) {
    throw "The selected Python must be 3.12/3.11 and contain an installed neurosafe_studio package."
}

& $PythonPath -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('PyInstaller') else 1)"
if ($LASTEXITCODE -ne 0) {
    if (-not $InstallBuildDependencies) {
        throw "PyInstaller is missing. Install it in .venv-studio or rerun with -InstallBuildDependencies."
    }
    & $PythonPath -m pip install --disable-pip-version-check --no-cache-dir pyinstaller
    if ($LASTEXITCODE -ne 0) {
        throw "Could not install PyInstaller in the Studio virtual environment."
    }
}

# Keep PyInstaller configuration, temporary files, and output inside the repository.
$LocalState = Join-Path $RepoRoot ".neurosafe-studio"
$TempPath = Join-Path $LocalState "tmp"
$PyInstallerCache = Join-Path $LocalState "pyinstaller"
New-Item -ItemType Directory -Path $TempPath, $PyInstallerCache, $DistPath -Force | Out-Null
$env:TEMP = $TempPath
$env:TMP = $TempPath
$env:PYINSTALLER_CONFIG_DIR = $PyInstallerCache

& $PythonPath -m PyInstaller --noconfirm --clean --distpath $DistPath --workpath $WorkPath $SpecPath
if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $OutputExe -PathType Leaf)) {
    throw "PyInstaller failed to produce $OutputExe"
}
$BuiltFile = Get-Item -LiteralPath $OutputExe
Write-Host "Built $($BuiltFile.FullName) ($($BuiltFile.Length) bytes). ROS/Gazebo are not bundled; WSL remains required."
