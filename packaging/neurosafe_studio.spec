# -*- mode: python ; coding: utf-8 -*-
"""Build only the Windows Studio UI; ROS 2 and Gazebo stay in WSL."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules


PACKAGING_DIR = Path(SPECPATH).resolve()
REPO_ROOT = PACKAGING_DIR.parent
ENTRY_POINT = PACKAGING_DIR / "neurosafe_studio_entry.py"
ASSETS_DIR = PACKAGING_DIR / "assets"

ICON = None
for icon_name in ("neurosafe_studio.ico", "neurosafe_studio.png"):
    candidate = ASSETS_DIR / icon_name
    if candidate.is_file():
        ICON = str(candidate)
        break

# Collect Studio-owned resources only. Do not add ros2_ws, ROS installations,
# Gazebo libraries, research data, reports, or user artifacts to this bundle.
datas = collect_data_files("neurosafe_studio")
hiddenimports = collect_submodules("neurosafe_studio")
excludes = [
    "rclpy",
    "ros2launch",
    "launch_ros",
    "ros_gz_sim",
    "ros_gz_bridge",
    "gazebo",
    "ignition",
    "gz",
]

analysis = Analysis(
    [str(ENTRY_POINT)],
    pathex=[str(REPO_ROOT / "src")],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name="NeuroSafe Studio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON,
)
