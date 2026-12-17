"""Testable desktop backend for simulated ROS 2 / Gazebo operation."""

from __future__ import annotations

import itertools
import math
import threading
import webbrowser
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from .companion import ACTIONS, CompanionClient
from .config import ConfigurationError, LaunchSpec, StudioConfig
from .experiments import ExperimentRunner
from .process import ManagedProcess, ProcessManager


class StudioBackend:
    """Coordinate owned processes, real telemetry, commands and seeded experiments."""

    def __init__(
        self,
        config: StudioConfig,
        *,
        processes: ProcessManager | None = None,
        companion: CompanionClient | None = None,
        auto_start_companion: bool = True,
    ) -> None:
        self.config = config
        self.on_log: Callable[[str, str], None] | None = None
        self.on_snapshot: Callable[[dict[str, Any]], None] | None = None
        self.on_connection: Callable[[bool], None] | None = None
        self.on_ack: Callable[[dict[str, Any]], None] | None = None
        self.on_experiment: Callable[[dict[str, Any]], None] | None = None
        self._latest: dict[str, Any] | None = None
        self._latest_lock = threading.Lock()
        self._fallback_counter = itertools.count(1)
        self.processes = processes or ProcessManager(config, on_log=self._process_log)
        self.companion = companion or CompanionClient(
            config.companion_host,
            config.companion_port,
            config.companion_token,
            on_snapshot=self._receive_snapshot,
            on_connection=self._companion_connection,
            on_ack=self._companion_ack,
            on_error=lambda message: self._process_log("companion", message),
        )
        self.experiments = ExperimentRunner(
            config, self.processes, on_update=self._experiment_update
        )
        if auto_start_companion:
            self.companion.start()

    def _process_log(self, name: str, line: str) -> None:
        if self.on_log is not None:
            self.on_log(name, line)

    def _receive_snapshot(self, data: dict[str, Any]) -> None:
        with self._latest_lock:
            self._latest = dict(data)
        if self.on_snapshot is not None:
            self.on_snapshot(dict(data))

    def _companion_connection(self, connected: bool) -> None:
        if self.on_connection is not None:
            self.on_connection(connected)

    def _companion_ack(self, ack: dict[str, Any]) -> None:
        if self.on_ack is not None:
            self.on_ack(ack)

    def _experiment_update(self, snapshot: dict[str, Any]) -> None:
        if self.on_experiment is not None:
            self.on_experiment(snapshot)

    @staticmethod
    def _age(data: dict[str, Any], field: str) -> float | None:
        ages = data.get("ages_s")
        if not isinstance(ages, dict):
            return None
        aliases = {
            "front_lidar": ("front_lidar", "scan"),
            "rear_lidar": ("rear_lidar", "rear_scan"),
        }
        for key in aliases.get(field, (field,)):
            value = ages.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                number = float(value)
                if math.isfinite(number) and number >= 0:
                    return number
        return None

    def _fresh(self, data: dict[str, Any], field: str) -> bool:
        age = self._age(data, field)
        return (
            data.get(field) is not None
            and age is not None
            and age <= self.config.telemetry_stale_s
        )

    @staticmethod
    def _connected_flag(data: dict[str, Any], key: str) -> bool | None:
        connected = data.get("connected")
        if isinstance(connected, dict):
            value = connected.get(key)
            return value if isinstance(value, bool) else None
        return None

    def telemetry(self) -> dict[str, Any]:
        """Return actual companion fields plus freshness-derived readiness.

        Process liveness never contributes to ROS/Gazebo readiness.  Missing sensor data
        remains ``None``/``unavailable`` and is never replaced with simulated telemetry.
        """

        with self._latest_lock:
            data = dict(self._latest) if self._latest is not None else {}
        companion_connected = self.companion.connected
        freshness = {
            field: (
                "fresh" if self._fresh(data, field)
                else "stale" if self._age(data, field) is not None
                else "unavailable"
            )
            for field in (
                "status",
                "eeg",
                "odometry",
                "front_lidar",
                "rear_lidar",
                "cmd_vel",
            )
        }
        ros_flag = self._connected_flag(data, "ros")
        gazebo_flag = self._connected_flag(data, "gazebo")
        ros_ready = (
            companion_connected
            and ros_flag is not False
            and self._fresh(data, "status")
            and self._fresh(data, "odometry")
        )
        simulation_ready = data.get("simulation_ready")
        telemetry_fresh = data.get("telemetry_fresh")
        if isinstance(simulation_ready, bool) and isinstance(telemetry_fresh, bool):
            gazebo_ready = companion_connected and simulation_ready and telemetry_fresh
        else:
            # Compatibility with the earlier companion protocol.
            gazebo_ready = (
                companion_connected
                and gazebo_flag is not False
                and self._fresh(data, "odometry")
                and self._fresh(data, "front_lidar")
            )
        connected = data.get("connected")
        nodes = data.get("nodes")
        if not isinstance(nodes, (dict, list)):
            nodes = connected.get("nodes") if isinstance(connected, dict) else None
        return {
            "data": data or None,
            "companion_connected": companion_connected,
            "ros_ready": ros_ready,
            "gazebo_ready": gazebo_ready,
            "freshness": freshness,
            "ages_s": data.get("ages_s", {}) if isinstance(data.get("ages_s"), dict) else {},
            "nodes": nodes if isinstance(nodes, (dict, list)) else {},
        }

    def start_gazebo(self, spec: LaunchSpec) -> ManagedProcess:
        # Only the two checked-in simulation worlds can be selected; no device plugins.
        return self.processes.start(
            "gazebo",
            ("gz", "sim", "-r", "-v", "3", self.config.worlds_wsl[spec.world]),
            requires_workspace=False,
        )

    def _studio_launch_command(
        self, spec: LaunchSpec, *, start_gazebo: bool
    ) -> tuple[str, ...]:
        """Use the ROS package's reviewed simulation + loopback companion launch."""

        if spec.mode == "eeg_replay" and not spec.predictions_csv:
            raise ConfigurationError("EEG replay requires an absolute WSL predictions_csv path")
        world_file = self.config.worlds_wsl[spec.world].rsplit("/", 1)[-1]
        command = [
            "ros2",
            "launch",
            "neurosafe_ros",
            "studio.launch.py",
            f"mode:={'integrated' if spec.mode == 'integrated' else 'eeg'}",
            f"world_file:={world_file}",
            f"start_gazebo:={'true' if start_gazebo else 'false'}",
            f"config_path:={self.config.config_path(spec.platform)}",
            f"profile:={'none' if spec.platform == 'robot' else 'wheelchair'}",
            f"scenario:={spec.scenario}",
            f"seed:={spec.seed}",
            f"port:={self.config.companion_port}",
            f"token:={self.config.companion_token}",
            # Interactive Studio keeps scripted intent available during slow WSL/Gazebo startup.
            # Recorded EEG replay remains a single pass unless its own launch options are changed.
            f"loop:={'true' if spec.mode == 'integrated' else 'false'}",
        ]
        if spec.mode == "eeg_replay":
            command.extend(
                [
                    f"predictions_csv:={spec.predictions_csv}",
                    f"held_out_subject:={spec.held_out_subject}",
                ]
            )
        return tuple(command)

    def start_ros(self, spec: LaunchSpec) -> ManagedProcess:
        """Start the selected ROS graph and companion without another Gazebo instance."""

        return self.processes.start(
            "ros",
            self._studio_launch_command(spec, start_gazebo=False),
            requires_workspace=True,
            build_if_missing=True,
        )

    def start_all(self, spec: LaunchSpec) -> ManagedProcess:
        """Start Gazebo, ROS nodes and the companion in one owned launch PGID."""

        return self.processes.start(
            "studio",
            self._studio_launch_command(spec, start_gazebo=True),
            requires_workspace=True,
            build_if_missing=True,
        )

    def build_workspace(self) -> ManagedProcess:
        """Explicit operator-requested colcon build (the other automatic build condition)."""

        return self.processes.start(
            "build",
            ("colcon", "build", "--symlink-install", "--packages-select", "neurosafe_ros"),
            requires_workspace=False,
        )

    def open_streamlit(self, *, open_browser: bool = True) -> ManagedProcess:
        process = self.processes.start(
            "streamlit",
            (
                self.config.wsl_python,
                "-m",
                "streamlit",
                "run",
                f"{self.config.repository_wsl}/app/embodied_simulator.py",
                "--server.address",
                "127.0.0.1",
                "--server.port",
                str(self.config.streamlit_port),
                "--server.headless",
                "true",
            ),
            # ProcessManager sources ``install/setup.bash`` relative to this cwd.
            cwd=self.config.workspace_wsl,
            requires_workspace=True,
        )
        if open_browser:
            webbrowser.open(f"http://127.0.0.1:{self.config.streamlit_port}/")
        return process

    def command(self, action: str) -> Future[dict[str, Any]]:
        if action not in ACTIONS:
            raise ValueError("Unsupported action")
        return self.companion.request(action)

    def _safety_command(self, action: str) -> Future[dict[str, Any]]:
        if action not in ("emergency_stop", "release_emergency_stop"):
            raise ValueError("Safety fallback only supports emergency stop and release")
        result: Future[dict[str, Any]] = Future()
        request = self.companion.request(action)

        def companion_done(future: Future[dict[str, Any]]) -> None:
            try:
                ack = future.result()
            except (ConnectionError, TimeoutError, OSError, RuntimeError) as exc:
                self._process_log(
                    "safety", f"companion unavailable ({exc}); using ROS topic fallback"
                )
                self._publish_emergency_fallback(action, result)
            else:
                if not result.done():
                    result.set_result(ack)

        request.add_done_callback(companion_done)
        return result

    def _publish_emergency_fallback(
        self, action: str, result: Future[dict[str, Any]]
    ) -> None:
        active = action == "emergency_stop"
        name = f"safety-{next(self._fallback_counter)}"
        try:
            self.processes.start(
                name,
                (
                    "ros2",
                    "topic",
                    "pub",
                    "--once",
                    "--qos-reliability",
                    "reliable",
                    "--qos-durability",
                    "transient_local",
                    "/neurosafe/emergency_stop",
                    "std_msgs/msg/Bool",
                    "{data: true}" if active else "{data: false}",
                ),
                requires_workspace=False,
                on_exit=lambda _process, code: self._fallback_done(result, action, code),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            if not result.done():
                result.set_result({"action": action, "ok": False, "message": str(exc)})

    @staticmethod
    def _fallback_done(
        result: Future[dict[str, Any]], action: str, returncode: int
    ) -> None:
        if not result.done():
            result.set_result(
                {
                    "action": action,
                    "ok": returncode == 0,
                    "message": (
                        f"ROS fallback publisher exited with code {returncode}; "
                        "this confirms publication execution, not physical actuation"
                    ),
                }
            )

    def emergency_stop(self) -> Future[dict[str, Any]]:
        return self._safety_command("emergency_stop")

    def release_emergency_stop(self) -> Future[dict[str, Any]]:
        return self._safety_command("release_emergency_stop")

    def stop_all(self) -> bool:
        # Prevent an experiment exit callback from scheduling its next seed while the
        # manager is draining the owned-process list.
        self.experiments.stop()
        return self.processes.stop_all()

    def close(self) -> None:
        self.companion.stop()
        self.experiments.stop()
        self.processes.stop_all()
