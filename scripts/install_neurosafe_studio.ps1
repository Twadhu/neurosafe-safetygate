[CmdletBinding()]
param(
    [switch]$SkipWsl,
    [switch]$ForceBuild,
    [switch]$NoShortcuts,
    [switch]$RunTests,
    [switch]$BuildExe,
    [switch]$Uninstall,
    [string]$Distro = "Ubuntu-24.04"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = [System.IO.Path]::GetFullPath((Split-Path -Parent $PSScriptRoot))
$VenvDir = Join-Path $RepoRoot ".venv-studio"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPythonw = Join-Path $VenvDir "Scripts\pythonw.exe"
$SettingsDir = Join-Path $RepoRoot ".neurosafe-studio"
$SettingsPath = Join-Path $SettingsDir "settings.json"
$BootstrapScript = Join-Path $RepoRoot "scripts\bootstrap_neurosafe_wsl.sh"
$LaunchScript = Join-Path $RepoRoot "scripts\launch_neurosafe_studio.ps1"
$BuildScript = Join-Path $RepoRoot "packaging\build_neurosafe_studio.ps1"
$StudioExe = Join-Path $RepoRoot "packaging\dist\NeuroSafe Studio.exe"
$script:WslRepoRoot = $null

function Write-Step {
    param([string]$Message)
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function ConvertTo-QuotedArgument {
    param([AllowEmptyString()][string]$Value)
    $Escaped = [regex]::Replace($Value, '(\\*)"', '$1$1\"')
    $Escaped = [regex]::Replace($Escaped, '(\\+)$', '$1$1')
    return '"' + $Escaped + '"'
}

function Assert-RepositoryChild {
    param([string]$Path)
    $FullPath = [System.IO.Path]::GetFullPath($Path)
    $RootPrefix = $RepoRoot.TrimEnd("\") + "\"
    if (-not $FullPath.StartsWith($RootPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to modify a path outside the repository: $FullPath"
    }
}

function Remove-LocalEnvironment {
    param([string]$Path)
    Assert-RepositoryChild $Path
    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }
    $Item = Get-Item -LiteralPath $Path -Force
    if (($Item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing to recursively remove a reparse point: $Path"
    }
    Remove-Item -LiteralPath $Path -Recurse -Force
}

function Remove-StudioShortcuts {
    $Desktop = [Environment]::GetFolderPath("Desktop")
    $Programs = [Environment]::GetFolderPath("Programs")
    $StartFolder = Join-Path $Programs "NeuroSafe Studio"
    $ShortcutPaths = @(
        (Join-Path $Desktop "NeuroSafe Studio.lnk"),
        (Join-Path $StartFolder "NeuroSafe Studio.lnk")
    )
    foreach ($ShortcutPath in $ShortcutPaths) {
        if (Test-Path -LiteralPath $ShortcutPath -PathType Leaf) {
            Remove-Item -LiteralPath $ShortcutPath -Force
        }
    }
    if (Test-Path -LiteralPath $StartFolder -PathType Container) {
        $Remaining = @(Get-ChildItem -LiteralPath $StartFolder -Force)
        if ($Remaining.Count -eq 0) {
            Remove-Item -LiteralPath $StartFolder -Force
        }
    }
}

function Find-StudioPython {
    $Candidates = @(
        [pscustomobject]@{ Name = "py.exe"; Prefix = @("-3.12") },
        [pscustomobject]@{ Name = "py.exe"; Prefix = @("-3.11") },
        [pscustomobject]@{ Name = "python.exe"; Prefix = @() },
        [pscustomobject]@{ Name = "python"; Prefix = @() }
    )
    $Probe = 'import sys; print(sys.executable) if sys.version_info.major == 3 and sys.version_info.minor in (11, 12) else sys.exit(1)'
    foreach ($Candidate in $Candidates) {
        $Command = Get-Command $Candidate.Name -ErrorAction SilentlyContinue
        if (-not $Command) {
            continue
        }
        $Prefix = $Candidate.Prefix
        $Output = @(& $Command.Source @Prefix -c $Probe 2>$null)
        if ($LASTEXITCODE -eq 0 -and $Output.Count -gt 0) {
            $Executable = ([string]$Output[-1]).Trim()
            if (Test-Path -LiteralPath $Executable -PathType Leaf) {
                return [pscustomobject]@{
                    FilePath = $Command.Source
                    ArgumentList = $Candidate.Prefix
                    Executable = $Executable
                }
            }
        }
    }
    throw "Python 3.12 or 3.11 was not found. Install a per-user Python and the Windows py launcher, then retry."
}

function Test-WslEnvironment {
    if ([string]::IsNullOrWhiteSpace($Distro)) {
        throw "The WSL distribution name cannot be empty."
    }
    $Wsl = Get-Command wsl.exe -ErrorAction SilentlyContinue
    if (-not $Wsl) {
        throw "WSL was not found. Enable WSL and install Ubuntu-24.04 before running this installer."
    }
    $DistroOutput = @(& $Wsl.Source --list --quiet 2>$null)
    if ($LASTEXITCODE -ne 0) {
        throw "WSL is installed but its distribution list could not be read."
    }
    $DistroNames = @($DistroOutput | ForEach-Object { ([string]$_).Replace("`0", "").Trim() } | Where-Object { $_ })
    if ($DistroNames -notcontains $Distro) {
        throw "WSL distribution '$Distro' was not found. Available distributions: $($DistroNames -join ', ')"
    }

    # This is a read-only preflight; bootstrap_neurosafe_wsl.sh repeats it before changes.
    $Preflight = @'
set -e
. /etc/os-release
test "$ID" = "ubuntu"
test "$VERSION_ID" = "24.04"
test -r /opt/ros/jazzy/setup.bash
. /opt/ros/jazzy/setup.bash
command -v ros2 >/dev/null
command -v gz >/dev/null
command -v colcon >/dev/null
gz sim --versions 2>&1 | grep -qE '^8([.]|$)'
'@
    # --exec preserves the multiline script as one argv element on Windows 11/WSL.
    & $Wsl.Source -d $Distro --exec bash -lc $Preflight
    if ($LASTEXITCODE -ne 0) {
        throw "WSL preflight failed. Ubuntu 24.04, ROS Jazzy, Gazebo Harmonic (gz-sim 8.x), and colcon are required."
    }
    $WslPathOutput = @(& $Wsl.Source -d $Distro -- wslpath -a ($RepoRoot -replace "\\", "/"))
    if ($LASTEXITCODE -ne 0 -or $WslPathOutput.Count -eq 0) {
        throw "Could not translate the repository path for WSL."
    }
    $script:WslRepoRoot = ([string]$WslPathOutput[-1]).Trim()
}

function Test-StudioReady {
    param([switch]$IncludeTests)
    if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
        return $false
    }
    $Modules = @("neurosafe_studio", "PySide6", "streamlit", "jinja2", "plotly")
    if ($IncludeTests) {
        $Modules += @("pytest", "scipy", "sklearn", "mne", "joblib")
    }
    # Single quotes survive Windows PowerShell 5.1 native-argument reconstruction.
    $ModuleList = ($Modules | ForEach-Object { "'" + $_ + "'" }) -join ", "
    $Probe = @"
import importlib.util
import sys
if sys.version_info.major != 3 or sys.version_info.minor not in (11, 12):
    raise SystemExit(1)
missing = [name for name in ($ModuleList) if importlib.util.find_spec(name) is None]
raise SystemExit(1 if missing else 0)
"@
    & $VenvPython -c $Probe 2>$null
    return ($LASTEXITCODE -eq 0)
}

function Install-StudioPython {
    param([pscustomobject]$BasePython)
    if (-not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
        if (Test-Path -LiteralPath $VenvDir) {
            throw "$VenvDir exists but is not a usable virtual environment. Repair or remove that environment manually."
        }
        Write-Step "Creating the repository-local .venv-studio environment"
        $Prefix = $BasePython.ArgumentList
        & $BasePython.FilePath @Prefix -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to create .venv-studio."
        }
    }

    if (Test-StudioReady -IncludeTests:$RunTests) {
        Write-Step "Studio Python dependencies are already ready; skipping pip"
    }
    else {
        Write-Step "Installing the project with studio and dashboard extras"
        & $VenvPython -m pip --version
        if ($LASTEXITCODE -ne 0) {
            throw "pip is unavailable inside .venv-studio."
        }
        $Extras = "studio,dashboard"
        if ($RunTests) {
            # The quick suite still imports the EEG modules; install their real dependencies.
            $Extras += ",dev,eeg"
        }
        $ProjectSpec = "${RepoRoot}[$Extras]"
        & $VenvPython -m pip install --disable-pip-version-check --no-cache-dir --editable $ProjectSpec
        if ($LASTEXITCODE -ne 0) {
            throw "Project installation failed. Ensure pyproject.toml defines the studio and dashboard extras."
        }
    }
    if (-not (Test-StudioReady -IncludeTests:$RunTests)) {
        throw "The Studio environment is incomplete after installation; neurosafe_studio, PySide6, and dashboard dependencies are required."
    }
}

function Invoke-WslBootstrap {
    param([switch]$RemoveOnly)
    $Wsl = (Get-Command wsl.exe -ErrorAction Stop).Source
    if (-not $script:WslRepoRoot) {
        $WslPathOutput = @(& $Wsl -d $Distro -- wslpath -a ($RepoRoot -replace "\\", "/"))
        if ($LASTEXITCODE -ne 0 -or $WslPathOutput.Count -eq 0) {
            throw "Could not translate the repository path for WSL."
        }
        $script:WslRepoRoot = ([string]$WslPathOutput[-1]).Trim()
    }
    $WslArguments = @(
        "-d", $Distro, "--", "bash", "$script:WslRepoRoot/scripts/bootstrap_neurosafe_wsl.sh",
        "--repo", $script:WslRepoRoot
    )
    if ($RemoveOnly) {
        $WslArguments += "--uninstall"
    }
    elseif ($ForceBuild) {
        $WslArguments += "--force-build"
    }
    & $Wsl @WslArguments
    if ($LASTEXITCODE -ne 0) {
        throw "WSL bootstrap failed; review the diagnostic above. No sudo command was attempted."
    }
}

function New-StudioShortcuts {
    param([switch]$UseExe)
    Write-Step "Creating per-user Desktop and Start Menu shortcuts"
    $Desktop = [Environment]::GetFolderPath("Desktop")
    $Programs = [Environment]::GetFolderPath("Programs")
    $StartFolder = Join-Path $Programs "NeuroSafe Studio"
    New-Item -ItemType Directory -Path $StartFolder -Force | Out-Null

    if ($UseExe) {
        $TargetPath = $StudioExe
        $Arguments = @("--repo", $RepoRoot, "--distro", $Distro)
        $IconLocation = "$StudioExe,0"
    }
    else {
        $TargetPath = (Get-Command powershell.exe -ErrorAction Stop).Source
        $Arguments = @(
            "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
            "-File", $LaunchScript, "-RepoRoot", $RepoRoot, "-Distro", $Distro
        )
        $IconLocation = "$VenvPythonw,0"
    }
    $IconCandidate = Join-Path $RepoRoot "packaging\assets\neurosafe_studio.ico"
    if (-not $UseExe -and (Test-Path -LiteralPath $IconCandidate -PathType Leaf)) {
        $IconLocation = "$IconCandidate,0"
    }
    $ArgumentString = ($Arguments | ForEach-Object { ConvertTo-QuotedArgument $_ }) -join " "
    $Shell = New-Object -ComObject WScript.Shell
    New-Item -ItemType Directory -Path $SettingsDir -Force | Out-Null
    foreach ($ShortcutPath in @((Join-Path $Desktop "NeuroSafe Studio.lnk"), (Join-Path $StartFolder "NeuroSafe Studio.lnk"))) {
        # WScript.Shell on some Windows 11 locales cannot save directly to a
        # non-ASCII OneDrive Desktop. Save locally, then move with Unicode-aware .NET IO.
        $TemporaryShortcut = Join-Path $SettingsDir ("shortcut-" + [Guid]::NewGuid().ToString("N") + ".lnk")
        try {
            $Shortcut = $Shell.CreateShortcut($TemporaryShortcut)
            $Shortcut.TargetPath = $TargetPath
            $Shortcut.Arguments = $ArgumentString
            $Shortcut.WorkingDirectory = $RepoRoot
            $Shortcut.Description = "NeuroSafe Studio research simulation interface"
            $Shortcut.IconLocation = $IconLocation
            $Shortcut.Save()
            Move-Item -LiteralPath $TemporaryShortcut -Destination $ShortcutPath -Force
        }
        finally {
            if (Test-Path -LiteralPath $TemporaryShortcut -PathType Leaf) {
                Remove-Item -LiteralPath $TemporaryShortcut -Force
            }
        }
    }
}

function Save-StudioSettings {
    New-Item -ItemType Directory -Path $SettingsDir -Force | Out-Null
    $Settings = [ordered]@{
        schemaVersion = 1
        repoRoot = $RepoRoot
        distro = $Distro
        python = $VenvPython
        pythonw = $VenvPythonw
        wslRepoRoot = $script:WslRepoRoot
        executable = $(if ($BuildExe) { $StudioExe } else { $null })
        shortcuts = (-not $NoShortcuts)
        installedAtUtc = [DateTime]::UtcNow.ToString("o")
        pyprojectSha256 = (Get-FileHash -LiteralPath (Join-Path $RepoRoot "pyproject.toml") -Algorithm SHA256).Hash
    }
    $Settings | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $SettingsPath -Encoding UTF8
}

function Uninstall-Studio {
    Write-Step "Removing only NeuroSafe Studio shortcuts and generated executables/environments"
    Remove-StudioShortcuts
    Remove-LocalEnvironment $VenvDir
    if (Test-Path -LiteralPath $StudioExe -PathType Leaf) {
        Assert-RepositoryChild $StudioExe
        Remove-Item -LiteralPath $StudioExe -Force
    }
    if (-not $SkipWsl) {
        if (Get-Command wsl.exe -ErrorAction SilentlyContinue) {
            Invoke-WslBootstrap -RemoveOnly
        }
        else {
            Write-Warning "WSL is unavailable; .venv-wsl was left untouched."
        }
    }
    Write-Host "Uninstall complete. Local settings, user data, reports, artifacts, and ROS workspace results were preserved."
}

if ($Uninstall) {
    if ((Test-Path -LiteralPath $SettingsPath -PathType Leaf) -and -not $PSBoundParameters.ContainsKey("Distro")) {
        $OldSettings = Get-Content -LiteralPath $SettingsPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($OldSettings.distro) {
            $Distro = [string]$OldSettings.distro
        }
    }
    Uninstall-Studio
    return
}

if ([Environment]::OSVersion.Version.Build -lt 22000) {
    throw "NeuroSafe Studio installation requires Windows 11 (build 22000 or newer)."
}
foreach ($RequiredFile in @((Join-Path $RepoRoot "pyproject.toml"), $BootstrapScript, $LaunchScript)) {
    if (-not (Test-Path -LiteralPath $RequiredFile -PathType Leaf)) {
        throw "Required repository file is missing: $RequiredFile"
    }
}

Write-Step "Checking Windows Python 3.12/3.11"
$BasePython = Find-StudioPython
Write-Host "Using $($BasePython.Executable)"
if (-not $SkipWsl) {
    Write-Step "Checking WSL, Ubuntu 24.04, ROS Jazzy, Gazebo Harmonic, and colcon"
    Test-WslEnvironment
}
else {
    Write-Warning "Skipping all WSL checks and the ROS colcon build (-SkipWsl)."
}

Install-StudioPython -BasePython $BasePython
if ($RunTests) {
    Write-Step "Running optional quick Python tests (slow-marked tests excluded)"
    & $VenvPython -m pytest -q tests -x -m "not slow"
    if ($LASTEXITCODE -ne 0) {
        throw "Quick Python tests failed."
    }
}
if (-not $SkipWsl) {
    Write-Step "Preparing the WSL venv and building ROS only when necessary"
    Invoke-WslBootstrap
}
if ($BuildExe) {
    Write-Step "Building the optional PyInstaller executable (without ROS/Gazebo)"
    & $BuildScript -PythonPath $VenvPython -InstallBuildDependencies
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $StudioExe -PathType Leaf)) {
        throw "PyInstaller did not produce $StudioExe"
    }
}
Save-StudioSettings
if (-not $NoShortcuts) {
    New-StudioShortcuts -UseExe:$BuildExe
}
else {
    Write-Host "Skipping shortcuts (-NoShortcuts)."
}

Write-Step "NeuroSafe Studio is ready for offline launch"
if ($BuildExe) {
    Write-Host "Executable: $StudioExe"
}
else {
    Write-Host "Launch with: powershell -NoProfile -File `"$LaunchScript`""
}
