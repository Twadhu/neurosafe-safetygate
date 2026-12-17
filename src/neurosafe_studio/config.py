"""Validated configuration for the simulation-only NeuroSafe Studio backend."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath

PLATFORMS = ("robot", "wheelchair")
WORLDS = ("basic", "terrain")
MODES = ("integrated", "eeg_replay")
SCENARIOS = (
    "rest",
    "agreement",
    "disagreement",
    "noise",
    "dropouts",
    "stale",
    "future",
    "corrupt",
    "fault_injection",
)
# Scenarios accepted by the actual ``neurosafe integrated-sim`` 2-D experiment CLI.
EXPERIMENT_SCENARIOS = (
    "agreement",
    "rest",
    "conflict",
    "weak_channel",
    "obstacle",
    "blocked",
    "emergency",
    "stale",
    "reverse",
    "surface-change",
)
_DISTRO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_NAME_RE = re.compile(r"^[a-z][a-z0-9-]{0,48}$")


class ConfigurationError(ValueError):
    """Raised before a value can reach a shell, socket, or process boundary."""


def validate_name(value: str, label: str = "process name") -> str:
    if not isinstance(value, str) or not _NAME_RE.fullmatch(value):
        raise ConfigurationError(f"Invalid {label}; use lowercase letters, digits and '-'")
    return value


def validate_posix_path(value: str, label: str, *, optional: bool = False) -> str:
    if optional and not value:
        return ""
    if not isinstance(value, str) or not value or any(c in value for c in "\x00\r\n"):
        raise ConfigurationError(f"{label} must be a non-empty POSIX path")
    path = PurePosixPath(value)
    if not path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ConfigurationError(f"{label} must be absolute, normalized and contain no '..'")
    return value


def windows_to_wsl_path(value: str | Path) -> str:
    """Convert an absolute Windows path using WSL's standard ``/mnt/<drive>`` mount."""

    path = PureWindowsPath(value)
    if not path.is_absolute() or not path.drive or len(path.drive) != 2:
        raise ConfigurationError("An absolute drive-letter Windows path is required")
    drive = path.drive[0].lower()
    if not drive.isalpha():
        raise ConfigurationError("Invalid Windows drive")
    parts = [part for part in path.parts[1:] if part not in ("/", "\\")]
    if any(part in ("..", "") or any(c in part for c in "\x00\r\n") for part in parts):
        raise ConfigurationError("Unsafe Windows path")
    return "/" + "/".join((f"mnt/{drive}", *parts))


def validate_port(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1024 <= value <= 65535:
        raise ConfigurationError(f"{label} must be an integer in 1024..65535")
    return value


def parse_seeds(text: str, *, maximum: int = 100) -> tuple[int, ...]:
    """Parse editable comma/whitespace-separated positive seeds, preserving their order."""

    if not isinstance(text, str) or not text.strip():
        raise ConfigurationError("At least one seed is required")
    try:
        seeds = tuple(int(item) for item in re.split(r"[\s,]+", text.strip()) if item)
    except ValueError as exc:
        raise ConfigurationError("Seeds must be decimal integers") from exc
    if not 1 <= len(seeds) <= maximum:
        raise ConfigurationError(f"Use between 1 and {maximum} seeds")
    if any(seed < 1 or seed > 999_999 for seed in seeds):
        raise ConfigurationError("Each seed must be in 1..999999")
    if len(set(seeds)) != len(seeds):
        raise ConfigurationError("Duplicate seeds are not allowed")
    return seeds


@dataclass(frozen=True)
class LaunchSpec:
    """Operator-selected simulation parameters; no hardware profile is available."""

    platform: str = "robot"
    world: str = "basic"
    mode: str = "integrated"
    scenario: str = "agreement"
    seed: int = 1
    predictions_csv: str = ""
    held_out_subject: str = "1"

    def __post_init__(self) -> None:
        if self.platform not in PLATFORMS:
            raise ConfigurationError(f"platform must be one of {PLATFORMS}")
        if self.world not in WORLDS:
            raise ConfigurationError(f"world must be one of {WORLDS}")
        if self.mode not in MODES:
            raise ConfigurationError(f"mode must be one of {MODES}")
        if self.scenario not in SCENARIOS:
            raise ConfigurationError(f"scenario must be one of {SCENARIOS}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 1 <= self.seed <= 999_999:
            raise ConfigurationError("seed must be in 1..999999")
        validate_posix_path(self.predictions_csv, "predictions_csv", optional=True)
        if not isinstance(self.held_out_subject, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", self.held_out_subject):
            raise ConfigurationError("held_out_subject contains unsupported characters")


@dataclass(frozen=True)
class StudioConfig:
    """Process, ROS and loopback-companion settings.

    ``simulation_only`` is deliberately not configurable.  The backend exposes no device
    path, arbitrary command, hardware launch file, or non-loopback companion setting.
    """

    repository_root: Path
    repository_wsl: str
    workspace_wsl: str
    wsl_distro: str = "Ubuntu-24.04"
    ros_distro: str = "jazzy"
    ros_setup: str = "/opt/ros/jazzy/setup.bash"
    ros_domain_id: int = 73
    companion_host: str = "127.0.0.1"
    companion_port: int = 8765
    companion_token: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    streamlit_port: int = 8501
    run_root_wsl: str = "/tmp/neurosafe-studio"
    telemetry_stale_s: float = 3.0
    simulation_only: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "repository_root", Path(self.repository_root).resolve())
        if not _DISTRO_RE.fullmatch(self.wsl_distro):
            raise ConfigurationError("Invalid WSL distribution name")
        if not _DISTRO_RE.fullmatch(self.ros_distro):
            raise ConfigurationError("Invalid ROS distribution name")
        validate_posix_path(self.repository_wsl, "repository_wsl")
        validate_posix_path(self.workspace_wsl, "workspace_wsl")
        validate_posix_path(self.ros_setup, "ros_setup")
        validate_posix_path(self.run_root_wsl, "run_root_wsl")
        if self.companion_host != "127.0.0.1":
            raise ConfigurationError("The companion socket is restricted to 127.0.0.1")
        validate_port(self.companion_port, "companion_port")
        validate_port(self.streamlit_port, "streamlit_port")
        if (
            isinstance(self.ros_domain_id, bool)
            or not isinstance(self.ros_domain_id, int)
            or not 1 <= self.ros_domain_id <= 232
        ):
            raise ConfigurationError("ROS_DOMAIN_ID must be in the dedicated range 1..232")
        if (
            not isinstance(self.companion_token, str)
            or not 16 <= len(self.companion_token) <= 256
            or any(character in self.companion_token for character in "\x00\r\n")
        ):
            raise ConfigurationError("companion_token must be 16..256 safe characters")
        if not 0.25 <= float(self.telemetry_stale_s) <= 60.0:
            raise ConfigurationError("telemetry_stale_s must be in 0.25..60")

    @classmethod
    def from_repository(cls, root: str | Path, **overrides: object) -> StudioConfig:
        repository_root = Path(root).resolve()
        repository_wsl = windows_to_wsl_path(repository_root)
        values: dict[str, object] = {
            "repository_root": repository_root,
            "repository_wsl": repository_wsl,
            "workspace_wsl": f"{repository_wsl}/ros2_ws",
        }
        values.update(overrides)
        return cls(**values)  # type: ignore[arg-type]

    @property
    def wsl_python(self) -> str:
        """ROS-aware repository venv prepared by the external WSL bootstrapper."""

        return f"{self.repository_wsl}/.venv-wsl/bin/python"

    @property
    def worlds_wsl(self) -> dict[str, str]:
        base = f"{self.repository_wsl}/ros2_ws/src/neurosafe_ros/worlds"
        return {
            "basic": f"{base}/neurosafe_world.sdf",
            "terrain": f"{base}/neurosafe_terrain_world.sdf",
        }

    def config_path(self, platform: str) -> str:
        if platform not in PLATFORMS:
            raise ConfigurationError("Unknown simulation platform")
        filename = "wheelchair.json" if platform == "wheelchair" else "default.json"
        return f"{self.repository_wsl}/config/{filename}"
