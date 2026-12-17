"""Desktop application entry point with lazy PySide6 loading."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from .backend import StudioBackend
from .config import StudioConfig


def repository_root() -> Path:
    configured = os.environ.get("NEUROSAFE_REPO_ROOT")
    return Path(configured).resolve() if configured else Path(__file__).resolve().parents[2]


def load_config(argv: Sequence[str] | None = None) -> StudioConfig:
    parser = argparse.ArgumentParser(description="NeuroSafe Studio — simulation only")
    parser.add_argument(
        "--repository", "--repo", dest="repository", type=Path, default=repository_root()
    )
    parser.add_argument("--distro", default=os.environ.get("NEUROSAFE_WSL_DISTRO", "Ubuntu-24.04"))
    parser.add_argument(
        "--ros-domain-id",
        type=int,
        default=int(os.environ.get("NEUROSAFE_ROS_DOMAIN_ID", "73")),
    )
    args = parser.parse_args(argv)
    overrides: dict[str, object] = {
        "wsl_distro": args.distro,
        "ros_domain_id": args.ros_domain_id,
    }
    token = os.environ.get("NEUROSAFE_COMPANION_TOKEN")
    if token:
        overrides["companion_token"] = token
    return StudioConfig.from_repository(args.repository, **overrides)


def main(argv: Sequence[str] | None = None) -> int:
    config = load_config(argv)
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        raise SystemExit(
            "PySide6 is required for NeuroSafe Studio. Install the desktop optional "
            "dependency in the package/installer configuration; no packages were installed "
            "automatically.\nPySide6 مطلوب لتشغيل الواجهة ولم يتم تثبيت أي حزم تلقائيًا."
        ) from exc
    from .ui import MainWindow

    application = QApplication([])
    application.setApplicationName("NeuroSafe Studio")
    application.setOrganizationName("NeuroSafe")
    application.setStyle("Fusion")
    backend = StudioBackend(config)
    window = MainWindow(backend)
    window.show()
    return application.exec()
