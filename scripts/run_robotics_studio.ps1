$ErrorActionPreference = "Stop"

if (-not (Test-Path ".\.venv\Scripts\streamlit.exe")) {
    Write-Host "The NeuroSafe environment is not installed yet."
    Write-Host "Run: .\scripts\setup_windows.ps1"
    exit 1
}

& .\.venv\Scripts\streamlit.exe run app\robotic_simulator.py
