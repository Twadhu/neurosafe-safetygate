from __future__ import annotations

import hmac
import json
import math
import re
import socket
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String

ALLOWED_ACTIONS = frozenset(
    {"emergency_stop", "release_emergency_stop", "pause", "resume", "reset"}
)
TOPIC_AGE_NAMES = (
    "status",
    "fused_prediction",
    "eeg_prediction",
    "front_lidar",
    "rear_lidar",
    "odometry",
    "cmd_vel",
)
WORLD_TELEMETRY_NAMES = ("status", "front_lidar", "rear_lidar", "odometry", "cmd_vel")
SIMULATION_REQUIRED_TELEMETRY = ("odometry", "front_lidar", "rear_lidar")
TELEMETRY_FRESH_AFTER_S = 2.0
MAX_COMMAND_LINE_BYTES = 64 * 1024
MAX_QUEUED_BYTES = 1024 * 1024


def emergency_qos() -> QoSProfile:
    """Retain the last emergency request for late-joining motor subscribers."""

    return QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )


class CommandRejected(ValueError):
    """A command that can be rejected without executing any side effects."""

    def __init__(self, message: str, action: str | None = None) -> None:
        super().__init__(message)
        self.action = action


def validate_command(payload: Any, expected_token: str) -> str:
    """Validate one JSON command without revealing whether an action exists."""

    action = payload.get("action") if isinstance(payload, dict) else None
    ack_action = action if isinstance(action, str) else None
    if not isinstance(payload, dict) or payload.get("type") != "command":
        raise CommandRejected("expected a JSON object with type='command'", ack_action)
    if not expected_token:
        raise CommandRejected("command token is not configured", ack_action)
    supplied_token = payload.get("token")
    if not isinstance(supplied_token, str) or not hmac.compare_digest(
        supplied_token.encode("utf-8"), expected_token.encode("utf-8")
    ):
        raise CommandRejected("invalid command token", ack_action)
    if action not in ALLOWED_ACTIONS:
        raise CommandRejected("unsupported action", ack_action)
    return action


def decode_json_payload(raw: str) -> Any:
    """Preserve real ROS payloads; retain malformed payloads as raw text."""

    try:
        return _json_safe(json.loads(raw))
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw


def _json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def stamp_to_seconds(stamp: Any) -> float | None:
    """Convert a ROS builtin_interfaces/Time stamp without inventing one."""

    sec = _finite(getattr(stamp, "sec", None))
    nanosec = _finite(getattr(stamp, "nanosec", None))
    if sec is None or nanosec is None:
        return None
    return sec + nanosec / 1_000_000_000.0


def summarize_lidar(message: LaserScan, received_at: float) -> dict[str, Any]:
    """Reduce a LaserScan to bounded telemetry; never transmit its ranges array."""

    ranges = getattr(message, "ranges", ())
    range_min = _finite(getattr(message, "range_min", None))
    range_max = _finite(getattr(message, "range_max", None))
    valid: list[float] = []
    for value in ranges:
        distance = _finite(value)
        if distance is None or distance <= 0.0:
            continue
        if range_min is not None and distance < range_min:
            continue
        if range_max is not None and distance > range_max:
            continue
        valid.append(distance)
    header = getattr(message, "header", None)
    return {
        "valid": len(valid),
        "total": len(ranges),
        "min": min(valid) if valid else None,
        "range": {"min": range_min, "max": range_max},
        "timestamp": stamp_to_seconds(getattr(header, "stamp", None)),
        "received_at": received_at,
    }


class StudioState:
    """Thread-safe, bounded ROS telemetry state with explicit reset generations."""

    def __init__(self, path_limit: int = 500) -> None:
        if path_limit <= 0:
            raise ValueError("path_limit must be positive")
        self._lock = threading.RLock()
        self.path: deque[dict[str, float]] = deque(maxlen=path_limit)
        self.status: Any = None
        self.eeg: dict[str, Any] | None = None
        self.odometry: dict[str, Any] | None = None
        self.front_lidar: dict[str, Any] | None = None
        self.rear_lidar: dict[str, Any] | None = None
        self.cmd_vel: dict[str, Any] | None = None
        self.generation = 0
        self._received_monotonic: dict[str, float] = {}
        self._latest_eeg_monotonic = float("-inf")

    def _mark_received(self, name: str, monotonic_now: float) -> None:
        self._received_monotonic[name] = monotonic_now

    def update_status(self, raw: str, monotonic_now: float) -> None:
        with self._lock:
            self.status = decode_json_payload(raw)
            self._mark_received("status", monotonic_now)

    def update_eeg(
        self,
        source: str,
        raw: str,
        received_at: float,
        monotonic_now: float,
    ) -> None:
        """Select the most recently received of fused and direct EEG predictions."""

        with self._lock:
            if monotonic_now < self._latest_eeg_monotonic:
                return
            payload = decode_json_payload(raw)
            if isinstance(payload, dict):
                eeg = dict(payload)
            else:
                eeg = {"data": payload}
            eeg["source"] = source
            eeg["received_at"] = received_at
            self.eeg = eeg
            self._latest_eeg_monotonic = monotonic_now
            self._mark_received(source, monotonic_now)

    def update_odometry(
        self, message: Odometry, received_at: float, monotonic_now: float
    ) -> None:
        pose = message.pose.pose
        twist = message.twist.twist
        position = {axis: _finite(getattr(pose.position, axis, None)) for axis in "xyz"}
        orientation = {
            axis: _finite(getattr(pose.orientation, axis, None)) for axis in "xyzw"
        }
        linear = {axis: _finite(getattr(twist.linear, axis, None)) for axis in "xyz"}
        angular = {axis: _finite(getattr(twist.angular, axis, None)) for axis in "xyz"}
        with self._lock:
            self.odometry = {
                "position": position,
                "orientation": orientation,
                "linear": linear,
                "angular": angular,
                "timestamp": stamp_to_seconds(message.header.stamp),
                "received_at": received_at,
            }
            x, y, z = position["x"], position["y"], position["z"]
            if x is not None and y is not None and z is not None:
                self.path.append({"x": x, "y": y, "z": z})
            self._mark_received("odometry", monotonic_now)

    def update_lidar(
        self,
        side: str,
        message: LaserScan,
        received_at: float,
        monotonic_now: float,
    ) -> None:
        summary = summarize_lidar(message, received_at)
        with self._lock:
            if side == "front_lidar":
                self.front_lidar = summary
            elif side == "rear_lidar":
                self.rear_lidar = summary
            else:
                raise ValueError("side must be front_lidar or rear_lidar")
            self._mark_received(side, monotonic_now)

    def update_cmd_vel(
        self, message: Twist, received_at: float, monotonic_now: float
    ) -> None:
        cmd_vel = {
            "linear": {
                axis: _finite(getattr(message.linear, axis, None)) for axis in "xyz"
            },
            "angular": {
                axis: _finite(getattr(message.angular, axis, None)) for axis in "xyz"
            },
            "received_at": received_at,
        }
        with self._lock:
            self.cmd_vel = cmd_vel
            self._mark_received("cmd_vel", monotonic_now)

    def clear_path(self) -> None:
        with self._lock:
            self.path.clear()

    def reset_world_telemetry(self) -> int:
        """Start a new world epoch; retain independent EEG/source telemetry."""

        with self._lock:
            self.generation += 1
            self.status = None
            self.odometry = None
            self.front_lidar = None
            self.rear_lidar = None
            self.cmd_vel = None
            self.path.clear()
            for name in WORLD_TELEMETRY_NAMES:
                self._received_monotonic.pop(name, None)
            return self.generation

    def snapshot(
        self, now: float, monotonic_now: float, connected: bool
    ) -> dict[str, Any]:
        with self._lock:
            ages = {
                name: (
                    max(0.0, monotonic_now - received)
                    if (received := self._received_monotonic.get(name)) is not None
                    else None
                )
                for name in TOPIC_AGE_NAMES
            }
            simulation_ready = all(
                getattr(self, name) is not None for name in SIMULATION_REQUIRED_TELEMETRY
            )
            telemetry_fresh = simulation_ready and all(
                ages[name] is not None and ages[name] <= TELEMETRY_FRESH_AFTER_S
                for name in SIMULATION_REQUIRED_TELEMETRY
            )
            return {
                "timestamp": now,
                "status": self.status,
                "eeg": self.eeg,
                "odometry": self.odometry,
                "front_lidar": self.front_lidar,
                "rear_lidar": self.rear_lidar,
                "cmd_vel": self.cmd_vel,
                "path": list(self.path),
                "ages_s": ages,
                "generation": self.generation,
                "socket_connected": bool(connected),
                "simulation_ready": simulation_ready,
                "telemetry_fresh": telemetry_fresh,
                # Kept for existing Studio clients; this describes only the socket.
                "connected": bool(connected),
            }


class GzWorldController:
    """Small, injectable subprocess adapter for the Gazebo world-control service."""

    REQUESTS: ClassVar[dict[str, str]] = {
        "pause": "pause: true",
        "resume": "pause: false",
        "reset": "reset { all: true }",
    }

    def __init__(
        self,
        timeout_s: float = 5.0,
        runner: Callable[..., Any] = subprocess.run,
    ) -> None:
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError("gz service timeout must be finite and positive")
        self.timeout_s = timeout_s
        self.runner = runner

    def execute(self, action: str) -> tuple[bool, str]:
        if action not in self.REQUESTS:
            return False, "action is not a Gazebo world-control action"
        command = [
            "gz",
            "service",
            "-s",
            "/world/neurosafe_world/control",
            "--reqtype",
            "gz.msgs.WorldControl",
            "--reptype",
            "gz.msgs.Boolean",
            "--timeout",
            str(max(1, int(self.timeout_s * 1000))),
            "--req",
            self.REQUESTS[action],
        ]
        try:
            result = self.runner(
                command,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
                shell=False,
            )
        except subprocess.TimeoutExpired:
            return False, f"Gazebo {action} timed out"
        except OSError as exc:
            return False, f"Gazebo {action} could not start: {exc}"
        output = f"{getattr(result, 'stdout', '')}\n{getattr(result, 'stderr', '')}"
        succeeded = result.returncode == 0 and bool(
            re.search(r"\bdata\s*:\s*true\b", output)
        )
        if succeeded:
            return True, f"Gazebo {action} succeeded"
        detail = " ".join(output.split())[:300] or f"exit code {result.returncode}"
        return False, f"Gazebo {action} failed: {detail}"


@dataclass
class _Client:
    sock: socket.socket
    incoming: bytearray = field(default_factory=bytearray)
    outgoing: bytearray = field(default_factory=bytearray)
    close_after_flush: bool = False


class StudioBridgeNode(Node):
    """Expose live ROS telemetry and narrowly scoped commands over local JSON-lines."""

    def __init__(self) -> None:
        super().__init__("neurosafe_studio_bridge")
        self.declare_parameter("port", 8765)
        self.declare_parameter("token", "")
        self.declare_parameter("path_limit", 500)
        self.declare_parameter("gz_service_timeout_s", 5.0)
        port = int(self.get_parameter("port").value)
        if not 1 <= port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        self.token = str(self.get_parameter("token").value)
        self.state = StudioState(int(self.get_parameter("path_limit").value))
        self.gz = GzWorldController(
            float(self.get_parameter("gz_service_timeout_s").value)
        )
        self._studio_clients: dict[socket.socket, _Client] = {}
        self._studio_clients_lock = threading.RLock()
        self._gz_lock = threading.Lock()
        self._gz_worker: threading.Thread | None = None
        self._closed = False

        self.emergency_publisher = self.create_publisher(
            Bool, "/neurosafe/emergency_stop", emergency_qos()
        )
        self.create_subscription(String, "/neurosafe/status", self.on_status, 10)
        self.create_subscription(
            String,
            "/neurosafe/fused_prediction",
            lambda message: self.on_eeg("fused_prediction", message),
            10,
        )
        self.create_subscription(
            String,
            "/neurosafe/eeg_prediction",
            lambda message: self.on_eeg("eeg_prediction", message),
            10,
        )
        self.create_subscription(
            LaserScan, "/scan", self.on_front_lidar, qos_profile_sensor_data
        )
        self.create_subscription(
            LaserScan, "/scan_rear", self.on_rear_lidar, qos_profile_sensor_data
        )
        self.create_subscription(Odometry, "/odom", self.on_odometry, 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10)

        self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server.bind(("127.0.0.1", port))
        self._server.listen(8)
        self._server.setblocking(False)
        self.create_timer(0.05, self.poll_studio_clients)
        self.create_timer(0.5, self.broadcast_snapshot)
        self.get_logger().info(f"Studio JSON-lines listening on 127.0.0.1:{port}")

    def on_status(self, message: String) -> None:
        self.state.update_status(message.data, time.monotonic())

    def on_eeg(self, source: str, message: String) -> None:
        self.state.update_eeg(source, message.data, time.time(), time.monotonic())

    def on_front_lidar(self, message: LaserScan) -> None:
        self.state.update_lidar(
            "front_lidar", message, time.time(), time.monotonic()
        )

    def on_rear_lidar(self, message: LaserScan) -> None:
        self.state.update_lidar("rear_lidar", message, time.time(), time.monotonic())

    def on_odometry(self, message: Odometry) -> None:
        self.state.update_odometry(message, time.time(), time.monotonic())

    def on_cmd_vel(self, message: Twist) -> None:
        self.state.update_cmd_vel(message, time.time(), time.monotonic())

    def poll_studio_clients(self) -> None:
        if self._closed:
            return
        self._accept_studio_clients()
        with self._studio_clients_lock:
            clients = list(self._studio_clients.values())
        for client in clients:
            self._read_client(client)
            with self._studio_clients_lock:
                still_connected = client.sock in self._studio_clients
            if still_connected:
                self._flush_client(client)

    def _accept_studio_clients(self) -> None:
        while True:
            try:
                sock, _address = self._server.accept()
            except BlockingIOError:
                return
            except OSError:
                return
            sock.setblocking(False)
            with self._studio_clients_lock:
                self._studio_clients[sock] = _Client(sock)

    def _read_client(self, client: _Client) -> None:
        if client.close_after_flush:
            return
        while True:
            try:
                chunk = client.sock.recv(65536)
            except BlockingIOError:
                break
            except OSError:
                self._drop_client(client)
                return
            if not chunk:
                self._drop_client(client)
                return
            client.incoming.extend(chunk)
            if len(client.incoming) > MAX_COMMAND_LINE_BYTES and b"\n" not in client.incoming:
                client.incoming.clear()
                client.close_after_flush = True
                self._send_json(
                    client,
                    {"type": "ack", "action": None, "ok": False, "message": "command too large"},
                )
                return
            while b"\n" in client.incoming:
                line, _, remainder = client.incoming.partition(b"\n")
                client.incoming = bytearray(remainder)
                if len(line) > MAX_COMMAND_LINE_BYTES:
                    client.incoming.clear()
                    client.close_after_flush = True
                    self._send_json(
                        client,
                        {"type": "ack", "action": None, "ok": False, "message": "command too large"},
                    )
                    return
                if line.strip():
                    self._handle_line(client, line)
            if len(chunk) < 65536:
                break

    def _handle_line(self, client: _Client, line: bytes) -> None:
        action: str | None = None
        try:
            payload = json.loads(line.decode("utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("action"), str):
                action = payload["action"]
            action = validate_command(payload, self.token)
            ok, message = self._execute_command(action)
        except (UnicodeDecodeError, json.JSONDecodeError):
            ok, message = False, "invalid JSON-lines command"
        except CommandRejected as exc:
            action, ok, message = exc.action, False, str(exc)
        except Exception as exc:  # noqa: BLE001  # A failed publisher must never be acknowledged as success.
            self.get_logger().error(f"Studio command failed: {exc}")
            ok, message = False, f"command execution failed: {exc}"
        self._send_json(
            client,
            {"type": "ack", "action": action, "ok": bool(ok), "message": message},
        )

    def _publish_emergency(self, active: bool) -> None:
        message = Bool()
        message.data = active
        self.emergency_publisher.publish(message)

    def _execute_command(self, action: str) -> tuple[bool, str]:
        if action == "emergency_stop":
            self._publish_emergency(True)
            return True, "emergency stop requested"
        if action == "release_emergency_stop":
            self._publish_emergency(False)
            return True, "emergency stop release requested"
        if action in ("pause", "reset"):
            # Physics control must never release the independently latched motor stop.
            self._publish_emergency(True)
        return self._start_gz_command(action)

    def _start_gz_command(self, action: str) -> tuple[bool, str]:
        with self._gz_lock:
            if self._gz_worker is not None:
                return False, "another Gazebo command is already in progress; request rejected"
            worker = threading.Thread(
                target=self._run_gz_command,
                args=(action,),
                name=f"neurosafe-gz-{action}",
                daemon=True,
            )
            self._gz_worker = worker
            try:
                worker.start()
            except Exception:
                self._gz_worker = None
                raise
        if action == "resume":
            return True, (
                "Gazebo world resume requested; emergency stop state is unchanged; "
                "explicit release_emergency_stop is required for motion"
            )
        return True, (
            f"Gazebo world {action} requested; emergency stop remains requested; "
            "ROS nodes and intent/EEG sources were not reset or reprogrammed"
        )

    def _run_gz_command(self, action: str) -> None:
        try:
            try:
                ok, message = self.gz.execute(action)
            except Exception as exc:  # noqa: BLE001  # Keep the worker result explicit even for a faulty adapter.
                ok, message = False, f"Gazebo {action} failed: {exc}"
            if ok and action == "reset":
                generation = self.state.reset_world_telemetry()
                message += f"; world-derived telemetry cleared for generation {generation}"
            if action == "resume":
                message += (
                    "; Gazebo world only; emergency stop state is unchanged and explicit "
                    "release_emergency_stop is required for motion"
                )
            else:
                message += (
                    "; Gazebo world only; emergency stop remains requested; "
                    "ROS nodes and intent/EEG sources were not reset or reprogrammed"
                )
            self._broadcast_payload(
                {"type": "command_result", "action": action, "ok": bool(ok), "message": message}
            )
        finally:
            with self._gz_lock:
                self._gz_worker = None

    def broadcast_snapshot(self) -> None:
        if self._closed:
            return
        data = self.state.snapshot(time.time(), time.monotonic(), connected=True)
        data["nodes"] = [
            {"name": name, "namespace": namespace}
            for name, namespace in sorted(self.get_node_names_and_namespaces())
        ]
        self._broadcast_payload({"type": "snapshot", "data": data})

    def _broadcast_payload(self, payload: dict[str, Any]) -> None:
        if self._closed:
            return
        with self._studio_clients_lock:
            clients = list(self._studio_clients.values())
        for client in clients:
            self._send_json(client, payload)

    def _send_json(self, client: _Client, payload: dict[str, Any]) -> None:
        try:
            encoded = (
                json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                + "\n"
            ).encode("utf-8")
        except (TypeError, ValueError) as exc:
            self.get_logger().error(f"Could not encode Studio payload: {exc}")
            return
        with self._studio_clients_lock:
            if len(client.outgoing) + len(encoded) > MAX_QUEUED_BYTES:
                self._drop_client(client)
                return
            client.outgoing.extend(encoded)

    def _flush_client(self, client: _Client) -> None:
        with self._studio_clients_lock:
            while client.outgoing:
                try:
                    sent = client.sock.send(client.outgoing)
                except BlockingIOError:
                    return
                except OSError:
                    self._drop_client(client)
                    return
                if sent <= 0:
                    self._drop_client(client)
                    return
                del client.outgoing[:sent]
            if client.close_after_flush:
                self._drop_client(client)

    def _drop_client(self, client: _Client) -> None:
        with self._studio_clients_lock:
            if self._studio_clients.pop(client.sock, None) is not None:
                try:
                    client.sock.close()
                except OSError:
                    pass

    def shutdown(self) -> None:
        """Request a latched stop and close sockets; publication is not an arrival guarantee."""

        if self._closed:
            return
        self._closed = True
        try:
            self._publish_emergency(True)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"Could not publish emergency stop request: {exc}")
        with self._studio_clients_lock:
            clients = list(self._studio_clients.values())
        for client in clients:
            self._drop_client(client)
        try:
            self._server.close()
        except OSError:
            pass


def main(args: Any = None) -> None:
    rclpy.init(args=args)
    node: StudioBridgeNode | None = None
    try:
        node = StudioBridgeNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.shutdown()
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
