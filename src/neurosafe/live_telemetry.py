"""Optional ROS 2 telemetry bridge and geometry helpers for the live demonstration."""

# ruff: noqa: I001

import collections
import json
import math
import threading
import time
import typing


TOPICS = {
    "eeg": "/neurosafe/eeg_prediction",
    "status": "/neurosafe/status",
    "scan": "/scan",
    "odometry": "/odom",
    "cmd_vel": "/cmd_vel",
}


def _finite(value: typing.Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Return planar yaw after validating and normalising an odometry quaternion."""

    values = (qx, qy, qz, qw)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Quaternion values must be finite")
    norm = math.sqrt(sum(float(value) ** 2 for value in values))
    if norm < 1e-9:
        raise ValueError("Quaternion norm must be non-zero")
    x, y, z, w = (float(value) / norm for value in values)
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(sin_yaw, cos_yaw)


def lidar_world_points(
    scan: dict[str, typing.Any] | None,
    pose: dict[str, typing.Any] | None,
    *,
    sensor_offset_m: float = 0.28,
    sensor_height_m: float = 0.08,
    maximum_distance_m: float = 4.5,
) -> list[tuple[float, float, float]]:
    """Project valid 2D LaserScan returns into world coordinates for the 3D view."""

    if not scan or not pose:
        return []
    settings = (
        _finite(scan.get("angle_min")),
        _finite(scan.get("angle_increment")),
        _finite(scan.get("range_min")),
        _finite(scan.get("range_max")),
        _finite(pose.get("x")),
        _finite(pose.get("y")),
        _finite(pose.get("heading")),
        _finite(pose.get("z", 0.16)),
        _finite(sensor_offset_m),
        _finite(sensor_height_m),
        _finite(maximum_distance_m),
    )
    if any(value is None for value in settings):
        return []
    (
        angle_min,
        angle_increment,
        range_min,
        range_max,
        robot_x,
        robot_y,
        heading,
        robot_z,
        offset,
        sensor_height,
        maximum,
    ) = settings
    if (
        range_min < 0
        or range_max <= range_min
        or (len(scan.get("ranges", [])) > 1 and angle_increment == 0)
        or offset < 0
        or maximum <= 0
    ):
        return []

    sensor_x = robot_x + offset * math.cos(heading)
    sensor_y = robot_y + offset * math.sin(heading)
    points: list[tuple[float, float, float]] = []
    limit = min(range_max, maximum)
    for index, raw_distance in enumerate(scan.get("ranges", [])):
        distance = _finite(raw_distance)
        if distance is None or distance < max(range_min, 0.10) or distance >= limit:
            continue
        angle = heading + angle_min + index * angle_increment
        points.append(
            (
                sensor_x + distance * math.cos(angle),
                sensor_y + distance * math.sin(angle),
                robot_z + sensor_height,
            )
        )
    return points


class LiveTelemetryBuffer:
    """Thread-safe, bounded history populated by ROS 2 subscriber callbacks."""

    def __init__(self, history_limit: int = 600, path_limit: int = 1800) -> None:
        if history_limit < 1 or path_limit < 1:
            raise ValueError("History limits must be positive")
        self._lock = threading.RLock()
        self._started = time.monotonic()
        self._last_seen: dict[str, float] = {}
        self._eeg: dict[str, typing.Any] | None = None
        self._status: dict[str, typing.Any] | None = None
        self._scan: dict[str, typing.Any] | None = None
        self._odometry: dict[str, typing.Any] | None = None
        self._cmd_vel: dict[str, typing.Any] | None = None
        self._history: collections.deque[dict[str, typing.Any]] = collections.deque(maxlen=history_limit)
        self._eeg_history: collections.deque[dict[str, typing.Any]] = collections.deque(maxlen=history_limit)
        self._path: collections.deque[dict[str, float]] = collections.deque(maxlen=path_limit)
        self._errors: collections.deque[str] = collections.deque(maxlen=20)

    def _touch(self, topic: str) -> float:
        received = time.monotonic()
        self._last_seen[topic] = received
        return received

    def _error(self, message: str) -> None:
        with self._lock:
            self._errors.append(str(message)[:240])

    def _decode_json(self, raw: str, topic: str) -> dict[str, typing.Any] | None:
        try:
            payload = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            self._error(f"{topic}: invalid JSON ({exc})")
            return None
        if not isinstance(payload, dict):
            self._error(f"{topic}: expected a JSON object")
            return None
        return payload

    def update_eeg_json(self, raw: str) -> None:
        payload = self._decode_json(raw, TOPICS["eeg"])
        if payload is None:
            return
        probabilities = payload.get("probabilities", {})
        clean: dict[str, float] = {}
        if isinstance(probabilities, dict):
            for label, value in probabilities.items():
                number = _finite(value)
                if number is not None:
                    clean[str(label).upper()] = number
        payload["probabilities"] = clean
        with self._lock:
            received = self._touch("eeg")
            self._eeg = payload
            row: dict[str, typing.Any] = {
                "elapsed_s": round(received - self._started, 3),
                "command": str(payload.get("command", "UNKNOWN")).upper(),
                "confidence": max(clean.values(), default=0.0),
            }
            row.update(
                {
                    label: clean.get(label, clean.get("REST", 0.0) if label == "STOP" else 0.0)
                    for label in ("STOP", "LEFT", "RIGHT")
                }
            )
            self._eeg_history.append(row)

    def on_eeg_message(self, message: typing.Any) -> None:
        self.update_eeg_json(message.data)

    def on_status_message(self, message: typing.Any) -> None:
        self.update_status_json(message.data)

    def update_status_json(self, raw: str) -> None:
        payload = self._decode_json(raw, TOPICS["status"])
        if payload is None:
            return
        with self._lock:
            received = self._touch("status")
            self._status = payload
            fields = (
                "eeg_confidence",
                "eeg_entropy",
                "spiking_updates",
                "spiking_events",
                "spikes",
                "body_model_updates",
                "body_forward_gain",
                "body_turn_gain",
                "body_predicted_forward_mps",
                "body_measured_forward_mps",
                "body_predicted_turn_radps",
                "body_measured_turn_radps",
                "plant_forward_scale",
                "plant_turn_scale",
                "linear_x_mps",
                "angular_z_radps",
                "closest_obstacle_m",
                "swept_clearance_m",
                "lidar_valid_fraction",
            )
            row: dict[str, typing.Any] = {
                "elapsed_s": round(received - self._started, 3),
                "body_zone": payload.get("body_zone", "unknown"),
                "motor_skill": payload.get("motor_skill", "unknown"),
                "eeg_gate_decision": payload.get("eeg_gate_decision", "unknown"),
                "motor_decision": payload.get("motor_decision", "unknown"),
                "motion_gate_decision": payload.get(
                    "motion_gate_decision", payload.get("motor_decision", "unknown")
                ),
                "motion_gate_reason": payload.get(
                    "motion_gate_reason", payload.get("motor_reason", "")
                ),
                "eeg_gate_reasons": payload.get("eeg_gate_reasons", []),
                "neural_activity": payload.get("neural_activity", {}),
            }
            row.update({key: _finite(payload.get(key)) for key in fields})
            self._history.append(row)

    def update_scan(self, message: typing.Any) -> None:
        try:
            ranges = [float(value) for value in message.ranges]
            scan = {
                "ranges": ranges,
                "angle_min": float(message.angle_min),
                "angle_increment": float(message.angle_increment),
                "range_min": float(message.range_min),
                "range_max": float(message.range_max),
            }
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            self._error(f"{TOPICS['scan']}: invalid LaserScan ({exc})")
            return
        with self._lock:
            self._touch("scan")
            self._scan = scan

    def update_odometry(self, message: typing.Any) -> None:
        try:
            position = message.pose.pose.position
            orientation = message.pose.pose.orientation
            velocity = message.twist.twist
            x, y, z = float(position.x), float(position.y), float(position.z)
            heading = quaternion_to_yaw(
                orientation.x, orientation.y, orientation.z, orientation.w
            )
            linear = float(velocity.linear.x)
            angular = float(velocity.angular.z)
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            self._error(f"{TOPICS['odometry']}: invalid Odometry ({exc})")
            return
        values = (x, y, z, heading, linear, angular)
        if not all(math.isfinite(value) for value in values):
            self._error(f"{TOPICS['odometry']}: non-finite odometry values")
            return
        with self._lock:
            received = self._touch("odometry")
            self._odometry = {
                "x": x,
                "y": y,
                "z": z,
                "heading": heading,
                "linear_x_mps": linear,
                "angular_z_radps": angular,
            }
            self._path.append(
                {
                    "elapsed_s": round(received - self._started, 3),
                    "x": x,
                    "y": y,
                    "z": z,
                }
            )

    def update_cmd_vel(self, message: typing.Any) -> None:
        try:
            linear = float(message.linear.x)
            angular = float(message.angular.z)
        except (AttributeError, TypeError, ValueError, OverflowError) as exc:
            self._error(f"{TOPICS['cmd_vel']}: invalid Twist ({exc})")
            return
        if not math.isfinite(linear) or not math.isfinite(angular):
            self._error(f"{TOPICS['cmd_vel']}: non-finite velocity")
            return
        with self._lock:
            self._touch("cmd_vel")
            self._cmd_vel = {"linear_x_mps": linear, "angular_z_radps": angular}

    def reset_history(self) -> None:
        with self._lock:
            self._history.clear()
            self._eeg_history.clear()
            self._path.clear()
            self._started = time.monotonic()

    def snapshot(self) -> dict[str, typing.Any]:
        with self._lock:
            now = time.monotonic()
            ages = {
                key: round(max(0.0, now - received), 3)
                for key, received in self._last_seen.items()
            }
            return {
                "eeg": dict(self._eeg) if self._eeg is not None else None,
                "status": dict(self._status) if self._status is not None else None,
                "scan": dict(self._scan) if self._scan is not None else None,
                "odometry": dict(self._odometry) if self._odometry is not None else None,
                "cmd_vel": dict(self._cmd_vel) if self._cmd_vel is not None else None,
                "ages_s": ages,
                "history": list(self._history),
                "eeg_history": list(self._eeg_history),
                "path": list(self._path),
                "errors": list(self._errors),
            }


class RosTelemetryBridge:
    """Optional ROS 2 subscriber bridge. Importing this module does not require ROS 2."""

    def __init__(self) -> None:
        try:
            import rclpy
            from geometry_msgs.msg import Twist
            from nav_msgs.msg import Odometry
            from rclpy.impl.implementation_singleton import rclpy_implementation
            from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import LaserScan
            from std_msgs.msg import String
        except ImportError as exc:
            raise RuntimeError(
                "ROS 2 Python packages are unavailable. Run this dashboard in the "
                f"ROS 2 Jazzy environment after sourcing /opt/ros/jazzy/setup.bash. Details: {exc}"
            ) from exc

        self._rclpy = rclpy
        self._ros_errors = (
            RuntimeError, OSError, rclpy_implementation.RCLError, ExternalShutdownException
        )
        self.buffer = LiveTelemetryBuffer()
        try:
            if not rclpy.ok():
                rclpy.init(args=None)
            self.node = rclpy.create_node("neurosafe_live_demonstration")
            self.executor = SingleThreadedExecutor()
            self.executor.add_node(self.node)
            self._subscriptions = [
                self.node.create_subscription(
                    String, TOPICS["eeg"], self.buffer.on_eeg_message, 20
                ),
                self.node.create_subscription(
                    String, TOPICS["status"], self.buffer.on_status_message, 20
                ),
                self.node.create_subscription(
                    LaserScan,
                    TOPICS["scan"],
                    self.buffer.update_scan,
                    qos_profile_sensor_data,
                ),
                self.node.create_subscription(
                    Odometry,
                    TOPICS["odometry"],
                    self.buffer.update_odometry,
                    qos_profile_sensor_data,
                ),
                self.node.create_subscription(
                    Twist, TOPICS["cmd_vel"], self.buffer.update_cmd_vel, 20
                ),
            ]
            self._executor_thread = threading.Thread(
                target=self._spin_executor,
                name="neurosafe-ros-telemetry",
                daemon=True,
            )
            self._executor_thread.start()
        except self._ros_errors as exc:
            if hasattr(self, "executor"):
                self.executor.shutdown(timeout_sec=1.0)
            if hasattr(self, "node"):
                self.node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
            raise RuntimeError(f"Could not initialise the ROS 2 live bridge: {exc}") from exc

    def _spin_executor(self) -> None:
        try:
            self.executor.spin()
        except self._ros_errors as exc:  # Keep the dashboard alive and expose ROS errors.
            self.buffer._error(f"ROS 2 subscriber error: {exc}")

    def snapshot(self) -> dict[str, typing.Any]:
        return self.buffer.snapshot()

    def close(self) -> None:
        self.executor.shutdown(timeout_sec=2.0)
        self._executor_thread.join(timeout=2.0)
        self.executor.remove_node(self.node)
        self.node.destroy_node()
        if self._rclpy.ok():
            self._rclpy.shutdown()
