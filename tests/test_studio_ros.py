import importlib.util
import inspect
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

PACKAGE_ROOT = Path(__file__).parents[1] / "ros2_ws" / "src" / "neurosafe_ros"


class Twist:
    def __init__(self):
        self.linear = SimpleNamespace(x=0.0, y=0.0, z=0.0)
        self.angular = SimpleNamespace(x=0.0, y=0.0, z=0.0)


class Bool:
    def __init__(self):
        self.data = False


class QoSProfile:
    def __init__(self, depth, reliability, durability):
        self.depth = depth
        self.reliability = reliability
        self.durability = durability


@pytest.fixture
def bridge(monkeypatch):
    """Import the production module with message and rclpy test doubles."""

    modules = {
        "rclpy": ModuleType("rclpy"),
        "rclpy.node": SimpleNamespace(Node=object),
        "rclpy.qos": SimpleNamespace(
            QoSProfile=QoSProfile,
            ReliabilityPolicy=SimpleNamespace(RELIABLE="reliable"),
            DurabilityPolicy=SimpleNamespace(TRANSIENT_LOCAL="transient_local"),
            qos_profile_sensor_data=object(),
        ),
        "geometry_msgs": ModuleType("geometry_msgs"),
        "geometry_msgs.msg": SimpleNamespace(Twist=Twist),
        "nav_msgs": ModuleType("nav_msgs"),
        "nav_msgs.msg": SimpleNamespace(Odometry=type("Odometry", (), {})),
        "sensor_msgs": ModuleType("sensor_msgs"),
        "sensor_msgs.msg": SimpleNamespace(LaserScan=type("LaserScan", (), {})),
        "std_msgs": ModuleType("std_msgs"),
        "std_msgs.msg": SimpleNamespace(Bool=Bool, String=type("String", (), {})),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    name = "neurosafe_studio_bridge_under_test"
    spec = importlib.util.spec_from_file_location(
        name, PACKAGE_ROOT / "neurosafe_ros" / "studio_bridge_node.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _bare_node(bridge):
    node = object.__new__(bridge.StudioBridgeNode)
    node.token = "secret"
    node.state = bridge.StudioState()
    node.emergency_publisher = MagicMock()
    node.gz = MagicMock()
    node._studio_clients = {}
    node._studio_clients_lock = threading.RLock()
    node._gz_lock = threading.Lock()
    node._gz_worker = None
    node._closed = False
    node._server = MagicMock()
    node.get_logger = MagicMock()
    node.get_node_names_and_namespaces = MagicMock(
        return_value=[("neurosafe_motor", "/"), ("studio_bridge", "/")]
    )
    return node


def _register(node, bridge):
    client = bridge._Client(MagicMock())
    node._studio_clients[client.sock] = client
    return client


def _vector(x=0.0, y=0.0, z=0.0):
    return SimpleNamespace(x=x, y=y, z=z)


def _odometry(x, y, z=0.0):
    return SimpleNamespace(
        header=SimpleNamespace(stamp=SimpleNamespace(sec=12, nanosec=500_000_000)),
        pose=SimpleNamespace(pose=SimpleNamespace(
            position=_vector(x, y, z),
            orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        )),
        twist=SimpleNamespace(twist=SimpleNamespace(linear=_vector(0.2), angular=_vector())),
    )


def _scan():
    return SimpleNamespace(
        ranges=[0.5], range_min=0.08, range_max=8.0,
        header=SimpleNamespace(stamp=SimpleNamespace(sec=1, nanosec=0)),
    )


@pytest.mark.parametrize(
    "action",
    ["emergency_stop", "release_emergency_stop", "pause", "resume", "reset"],
)
def test_command_validation_accepts_only_the_five_authenticated_actions(bridge, action):
    payload = {"type": "command", "token": "secret", "action": action}
    assert bridge.validate_command(payload, "secret") == action


@pytest.mark.parametrize(
    ("payload", "token", "message"),
    [
        ({"type": "command", "token": "wrong", "action": "pause"}, "secret", "invalid"),
        ({"type": "command", "token": "", "action": "pause"}, "", "not configured"),
        ({"type": "command", "token": "secret", "action": "move"}, "secret", "unsupported"),
        ({"type": "snapshot", "token": "secret", "action": "pause"}, "secret", "expected"),
        ([], "secret", "expected"),
    ],
)
def test_command_validation_rejects_bad_tokens_types_and_actions(bridge, payload, token, message):
    with pytest.raises(bridge.CommandRejected, match=message):
        bridge.validate_command(payload, token)


def test_emergency_qos_is_reliable_and_transient_local(bridge):
    qos = bridge.emergency_qos()
    assert qos.depth == 1
    assert qos.reliability == "reliable"
    assert qos.durability == "transient_local"


def test_bridge_has_no_cmd_vel_publisher(bridge):
    source = inspect.getsource(bridge.StudioBridgeNode)
    assert "stop_publisher" not in source
    assert source.count("self.create_publisher(") == 1
    assert 'Twist, "/cmd_vel", self.on_cmd_vel' in source


def test_simulated_sources_does_not_shadow_rclpy_publishers_property():
    source = (PACKAGE_ROOT / "neurosafe_ros" / "simulated_intent_sources_node.py").read_text(
        encoding="utf-8"
    )
    assert "self.publishers =" not in source
    assert "self._channel_publishers =" in source
    assert "self._channel_publishers[expected_channel].publish(message)" in source


def test_emergency_and_release_only_publish_bool_with_request_ack(bridge):
    node = _bare_node(bridge)
    ok, message = node._execute_command("emergency_stop")
    assert ok and message == "emergency stop requested"
    assert node.emergency_publisher.publish.call_args.args[0].data is True
    ok, message = node._execute_command("release_emergency_stop")
    assert ok and message == "emergency stop release requested"
    assert node.emergency_publisher.publish.call_args.args[0].data is False
    assert node.emergency_publisher.publish.call_count == 2


def test_gz_controller_uses_argv_timeout_and_requires_explicit_true(bridge):
    runner = MagicMock(return_value=SimpleNamespace(returncode=0, stdout="data: true\n", stderr=""))
    controller = bridge.GzWorldController(timeout_s=2.0, runner=runner)
    ok, _ = controller.execute("reset")
    assert ok
    args, kwargs = runner.call_args
    assert args[0][:4] == ["gz", "service", "-s", "/world/neurosafe_world/control"]
    assert "gz.msgs.WorldControl" in args[0]
    assert "reset { all: true }" in args[0]
    assert kwargs["shell"] is False
    assert kwargs["timeout"] == 2.0
    runner.return_value = SimpleNamespace(returncode=0, stdout="data: false", stderr="")
    assert not controller.execute("pause")[0]
    runner.return_value = SimpleNamespace(returncode=1, stdout="data: true", stderr="")
    assert not controller.execute("resume")[0]


def test_gz_controller_reports_timeout_and_missing_executable(bridge):
    runner = MagicMock(side_effect=subprocess.TimeoutExpired(cmd="gz", timeout=1))
    controller = bridge.GzWorldController(timeout_s=1.0, runner=runner)
    assert controller.execute("pause") == (False, "Gazebo pause timed out")
    runner.side_effect = FileNotFoundError("gz")
    assert not controller.execute("reset")[0]


def test_lidar_summary_is_bounded_and_filters_invalid_ranges(bridge):
    scan = SimpleNamespace(
        ranges=[1.0, float("nan"), float("inf"), -1.0, 0.01, 9.0, 2.0],
        range_min=0.08, range_max=8.0,
        header=SimpleNamespace(stamp=SimpleNamespace(sec=4, nanosec=25)),
    )
    summary = bridge.summarize_lidar(scan, received_at=8.0)
    assert summary == {
        "valid": 2, "total": 7, "min": 1.0,
        "range": {"min": 0.08, "max": 8.0},
        "timestamp": 4.000000025, "received_at": 8.0,
    }
    assert "ranges" not in summary


def test_eeg_uses_latest_received_topic_and_labels_source(bridge):
    state = bridge.StudioState()
    state.update_eeg("eeg_prediction", '{"command":"LEFT"}', 10.0, 1.0)
    state.update_eeg("fused_prediction", '{"command":"STOP"}', 11.0, 2.0)
    assert state.eeg["command"] == "STOP"
    assert state.eeg["source"] == "fused_prediction"
    assert state.eeg["received_at"] == 11.0


def test_snapshot_distinguishes_socket_readiness_and_freshness(bridge):
    state = bridge.StudioState(path_limit=2)
    initial = state.snapshot(now=10.0, monotonic_now=6.0, connected=True)
    assert initial["connected"] is True and initial["socket_connected"] is True
    assert initial["simulation_ready"] is False
    assert initial["telemetry_fresh"] is False
    assert initial["generation"] == 0

    state.update_status('{"output_command":"STOP","bad":NaN}', 1.0)
    state.update_eeg("eeg_prediction", '{"command":"STOP"}', 5.0, 1.5)
    state.update_lidar("front_lidar", _scan(), 5.0, 5.0)
    state.update_lidar("rear_lidar", _scan(), 5.0, 5.1)
    for index in range(4):
        state.update_odometry(_odometry(index, index + 0.5), 5.0, 5.0 + index / 10)
    state.update_cmd_vel(Twist(), 5.0, 4.0)
    snapshot = state.snapshot(now=10.0, monotonic_now=6.0, connected=True)
    assert set(snapshot) == {
        "timestamp", "status", "eeg", "odometry", "front_lidar", "rear_lidar",
        "cmd_vel", "path", "ages_s", "generation", "socket_connected",
        "simulation_ready", "telemetry_fresh", "connected",
    }
    assert snapshot["status"]["bad"] is None
    assert snapshot["path"] == [
        {"x": 2.0, "y": 2.5, "z": 0.0}, {"x": 3.0, "y": 3.5, "z": 0.0},
    ]
    assert snapshot["simulation_ready"] is True
    assert snapshot["telemetry_fresh"] is True
    stale = state.snapshot(now=12.0, monotonic_now=9.0, connected=False)
    assert stale["simulation_ready"] is True
    assert stale["telemetry_fresh"] is False
    assert stale["socket_connected"] is False
    json.dumps(snapshot, allow_nan=False)


def test_socket_snapshot_is_json_lines_envelope_without_beams(bridge, monkeypatch):
    node = _bare_node(bridge)
    client = _register(node, bridge)
    monkeypatch.setattr(bridge.time, "time", lambda: 20.0)
    monkeypatch.setattr(bridge.time, "monotonic", lambda: 5.0)
    node.broadcast_snapshot()
    payload = json.loads(client.outgoing.decode("utf-8"))
    assert client.outgoing.endswith(b"\n")
    assert payload["type"] == "snapshot"
    assert payload["data"]["timestamp"] == 20.0
    assert payload["data"]["socket_connected"] is True
    assert payload["data"]["nodes"] == [
        {"name": "neurosafe_motor", "namespace": "/"},
        {"name": "studio_bridge", "namespace": "/"},
    ]
    assert payload["data"]["simulation_ready"] is False
    assert "ranges" not in client.outgoing.decode("utf-8")


def test_json_line_command_returns_ack_payload(bridge):
    node = _bare_node(bridge)
    node._execute_command = MagicMock(return_value=(True, "requested"))
    client = _register(node, bridge)
    node._handle_line(client, b'{"type":"command","token":"secret","action":"pause"}')
    ack = json.loads(client.outgoing.decode("utf-8"))
    assert ack == {"type": "ack", "action": "pause", "ok": True, "message": "requested"}


def test_handle_line_does_not_block_on_gz_and_rejects_concurrent_request(bridge, monkeypatch):
    node = _bare_node(bridge)
    node.gz.execute.side_effect = AssertionError("executor must not invoke gz")
    workers = []

    class WorkerMock:
        def __init__(self, target, args, name, daemon):
            self.target, self.args, self.name, self.daemon = target, args, name, daemon
            workers.append(self)

        def start(self):
            return None

    monkeypatch.setattr(bridge.threading, "Thread", WorkerMock)
    client = _register(node, bridge)
    started = time.perf_counter()
    node._handle_line(client, b'{"type":"command","token":"secret","action":"pause"}')
    elapsed = time.perf_counter() - started
    assert elapsed < 0.1
    assert len(workers) == 1 and workers[0].args == ("pause",)
    assert node.emergency_publisher.publish.call_args.args[0].data is True
    first_ack = json.loads(client.outgoing.splitlines()[0])
    assert first_ack["ok"] is True and "requested" in first_ack["message"]

    node._handle_line(client, b'{"type":"command","token":"secret","action":"reset"}')
    second_ack = json.loads(client.outgoing.splitlines()[1])
    assert second_ack["ok"] is False
    assert "already in progress" in second_ack["message"]
    assert len(workers) == 1
    node.gz.execute.assert_not_called()


def test_pause_reset_reserve_emergency_but_resume_does_not_release_it(bridge, monkeypatch):
    node = _bare_node(bridge)

    class WorkerMock:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            pass

    monkeypatch.setattr(bridge.threading, "Thread", lambda **kwargs: WorkerMock(**kwargs))
    assert node._execute_command("pause")[0]
    assert node.emergency_publisher.publish.call_count == 1
    assert node.emergency_publisher.publish.call_args.args[0].data is True
    node._gz_worker = None  # Simulate completion before the next request.
    _, resume_message = node._execute_command("resume")
    assert node.emergency_publisher.publish.call_count == 1
    assert "explicit release_emergency_stop" in resume_message
    node._gz_worker = None
    assert node._execute_command("reset")[0]
    assert node.emergency_publisher.publish.call_count == 2
    assert node.emergency_publisher.publish.call_args.args[0].data is True


def test_reset_worker_clears_world_state_and_ages_only_after_success(bridge):
    node = _bare_node(bridge)
    client = _register(node, bridge)
    node.state.update_status('{"output_command":"FORWARD"}', 1.0)
    node.state.update_eeg("eeg_prediction", '{"command":"LEFT"}', 5.0, 1.2)
    node.state.update_odometry(_odometry(1, 2), 5.0, 2.0)
    node.state.update_lidar("front_lidar", _scan(), 5.0, 2.0)
    node.state.update_lidar("rear_lidar", _scan(), 5.0, 2.0)
    node.state.update_cmd_vel(Twist(), 5.0, 2.0)
    node.gz.execute.return_value = (True, "Gazebo reset succeeded")
    node._run_gz_command("reset")
    snapshot = node.state.snapshot(10.0, 5.0, True)
    assert snapshot["generation"] == 1
    assert snapshot["path"] == []
    for name in ("status", "odometry", "front_lidar", "rear_lidar", "cmd_vel"):
        assert snapshot[name] is None
        assert snapshot["ages_s"][name] is None
    assert snapshot["eeg"]["command"] == "LEFT"
    assert snapshot["ages_s"]["eeg_prediction"] == pytest.approx(3.8)
    result = json.loads(client.outgoing.decode("utf-8"))
    assert result["type"] == "command_result" and result["ok"] is True
    assert "generation 1" in result["message"]
    assert "were not reset or reprogrammed" in result["message"]
    assert node._gz_worker is None


def test_failed_reset_preserves_world_generation_and_reports_failure(bridge):
    node = _bare_node(bridge)
    client = _register(node, bridge)
    node.state.update_odometry(_odometry(1, 2), 5.0, 2.0)
    node.gz.execute.return_value = (False, "Gazebo reset failed: unavailable")
    node._run_gz_command("reset")
    assert node.state.generation == 0
    assert len(node.state.path) == 1
    result = json.loads(client.outgoing.decode("utf-8"))
    assert result["ok"] is False and "unavailable" in result["message"]


def test_oversized_line_without_newline_rejects_once_and_closes_after_flush(bridge):
    node = _bare_node(bridge)
    client = _register(node, bridge)
    client.sock.recv = MagicMock(return_value=b"x" * (bridge.MAX_COMMAND_LINE_BYTES + 1))
    client.sock.send = MagicMock(side_effect=lambda payload: len(payload))
    node._read_client(client)
    assert client.close_after_flush is True
    assert client.incoming == bytearray()
    assert len(client.outgoing.splitlines()) == 1
    assert json.loads(client.outgoing.decode("utf-8"))["message"] == "command too large"
    node._read_client(client)
    assert client.sock.recv.call_count == 1
    assert len(client.outgoing.splitlines()) == 1
    node._flush_client(client)
    client.sock.close.assert_called_once()
    assert client.sock not in node._studio_clients


def test_shutdown_requests_emergency_only_and_closes_server_and_studio_clients(bridge):
    node = _bare_node(bridge)
    client = _register(node, bridge)
    node.shutdown()
    node.shutdown()
    assert node.emergency_publisher.publish.call_count == 1
    assert node.emergency_publisher.publish.call_args.args[0].data is True
    client.sock.close.assert_called_once()
    node._server.close.assert_called_once()
    assert not node._studio_clients
