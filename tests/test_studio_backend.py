from __future__ import annotations

import io
import json
import subprocess
import threading
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from neurosafe_studio.backend import StudioBackend
from neurosafe_studio.companion import ACTIONS, SNAPSHOT_FIELDS, CompanionClient
from neurosafe_studio.config import (
    ConfigurationError,
    LaunchSpec,
    StudioConfig,
    parse_seeds,
    windows_to_wsl_path,
)
from neurosafe_studio.process import ProcessManager, group_command


def make_config(root: str = "/repo") -> StudioConfig:
    return StudioConfig(
        repository_root=Path("."),
        repository_wsl=root,
        workspace_wsl=f"{root}/ros2_ws",
        companion_token="unit-test-token-with-enough-entropy",
    )


class FakeCompanion:
    def __init__(self, outcome: str = "ok") -> None:
        self.connected = True
        self.outcome = outcome
        self.requests: list[str] = []

    def request(self, action: str) -> Future:
        self.requests.append(action)
        future: Future = Future()
        if self.outcome == "ok":
            future.set_result({"action": action, "ok": True, "message": "ack"})
        elif self.outcome == "timeout":
            future.set_exception(TimeoutError("timeout"))
        else:
            future.set_exception(ConnectionError("offline"))
        return future

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


class FakeProcesses:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.run_directory = "/tmp/neurosafe-test"
        self.stop_all = Mock(return_value=True)

    def start(self, name, argv, **kwargs):
        self.calls.append({"name": name, "argv": tuple(argv), **kwargs})
        return SimpleNamespace(name=name, argv=tuple(argv))

    def stop(self, name):
        return True


class ConfigTests(unittest.TestCase):
    def test_windows_path_and_defaults(self):
        self.assertEqual(
            windows_to_wsl_path(r"C:\Users\My PC\repo"),
            "/mnt/c/Users/My PC/repo",
        )
        config = make_config()
        self.assertEqual(config.companion_host, "127.0.0.1")
        self.assertEqual(config.companion_port, 8765)
        self.assertTrue(config.simulation_only)
        self.assertIn("neurosafe_terrain_world.sdf", config.worlds_wsl["terrain"])

    def test_invalid_boundaries_are_rejected(self):
        with self.assertRaises(ConfigurationError):
            StudioConfig(Path("."), "/repo", "/repo/ros2_ws", companion_host="0.0.0.0", companion_token="x" * 20)
        with self.assertRaises(ConfigurationError):
            StudioConfig(Path("."), "/repo/../other", "/repo/ros2_ws", companion_token="x" * 20)
        with self.assertRaises(ConfigurationError):
            StudioConfig(Path("."), "/repo", "/repo/ros2_ws", ros_domain_id=0, companion_token="x" * 20)
        with self.assertRaises(ConfigurationError):
            StudioConfig(Path("."), "/repo", "/repo/ros2_ws", wsl_distro="bad;name", companion_token="x" * 20)

    def test_launch_spec_and_seed_validation(self):
        self.assertEqual(parse_seeds("1, 2 3\n4"), (1, 2, 3, 4))
        for text in ("", "0", "1,1", "1,x", "1000000"):
            with self.subTest(text=text), self.assertRaises(ConfigurationError):
                parse_seeds(text)
        with self.assertRaises(ConfigurationError):
            LaunchSpec(platform="physical")
        with self.assertRaises(ConfigurationError):
            LaunchSpec(predictions_csv="relative.csv")


class FakePopen:
    def __init__(self, output: str) -> None:
        self.stdout = io.StringIO(output)
        self.returncode = None
        self.done = threading.Event()
        self.terminate_calls = 0
        self.kill_calls = 0

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if not self.done.wait(timeout):
            raise subprocess.TimeoutExpired("wsl", timeout)
        return self.returncode

    def terminate(self):
        self.terminate_calls += 1
        self.returncode = -15
        self.done.set()

    def kill(self):
        self.kill_calls += 1
        self.returncode = -9
        self.done.set()


class ProcessTests(unittest.TestCase):
    def test_wrapper_uses_setsid_owned_pgid_and_scoped_stop(self):
        fake = FakePopen("__NEUROSAFE_PGID__=4321\nreal stdout\n")
        popen = Mock(return_value=fake)
        runner = Mock(side_effect=lambda *args, **kwargs: (fake.terminate(), SimpleNamespace(returncode=0))[1])
        manager = ProcessManager(make_config(), popen_factory=popen, run_factory=runner)
        managed = manager.start("ros", ("ros2", "topic", "list"), requires_workspace=False)
        self.assertTrue(managed.pgid_ready.wait(1))
        self.assertEqual(managed.pgid, 4321)
        command = popen.call_args.args[0]
        self.assertEqual(command[:4], ["wsl.exe", "-d", "Ubuntu-24.04", "--exec"])
        self.assertEqual(len(command), 7, "wsl.exe must not receive discarded bash positional arguments")
        self.assertIn("NEUROSAFE_ARGV=(ros2 topic list)", command[6])
        self.assertIn("setsid", command[6])
        self.assertIn("ROS_LOCALHOST_ONLY=1", command[6])
        self.assertIn('[[ "$NEUROSAFE_BUILD_IF_MISSING" == "1" ]]', command[6])
        self.assertFalse(popen.call_args.kwargs["shell"])
        self.assertTrue(manager.stop("ros"))
        kill_command = runner.call_args.args[0]
        self.assertEqual(kill_command[-4:], ["kill", "-TERM", "--", "-4321"])
        self.assertNotIn("pkill", " ".join(kill_command))
        self.assertNotIn("--terminate", kill_command)

    def test_build_only_when_missing_or_explicit(self):
        fake = FakePopen("")
        popen = Mock(return_value=fake)
        manager = ProcessManager(make_config(), popen_factory=popen)
        manager.start("ros", ("ros2", "run", "x", "y"), build_if_missing=True)
        script = popen.call_args.args[0][6]
        self.assertIn('if [[ ! -f install/setup.bash ]]', script)
        self.assertIn("colcon build --symlink-install --packages-select neurosafe_ros", script)
        self.assertIn('[[ "$NEUROSAFE_BUILD_IF_MISSING" == "1" ]]', script)

    def test_stop_without_pgid_only_terminates_owned_popen(self):
        fake = FakePopen("")
        manager = ProcessManager(make_config(), popen_factory=Mock(return_value=fake), run_factory=Mock())
        managed = manager.start("custom", ("true",), requires_workspace=False)
        managed.pgid_ready.set()
        self.assertTrue(manager.stop("custom", timeout=0.1))
        self.assertEqual(fake.terminate_calls, 1)
        manager._run.assert_not_called()  # type: ignore[attr-defined]

    def test_group_command_quotes_every_argument(self):
        command = group_command([("ros2", "run", "package name", "node;bad")])
        self.assertEqual(command[:2], ("bash", "-lc"))
        self.assertIn("'package name'", command[2])
        self.assertIn("'node;bad'", command[2])
        with self.assertRaises(ValueError):
            group_command([("bad\ncommand",)])


class CompanionTests(unittest.TestCase):
    def make_client(self) -> CompanionClient:
        return CompanionClient("127.0.0.1", 8765, "token-with-enough-entropy", command_timeout_s=5)

    def test_snapshot_preserves_only_actual_fields(self):
        client = self.make_client()
        received = []
        client.on_snapshot = received.append
        client.handle_line(json.dumps({"type": "snapshot", "data": {"timestamp": 12.5, "odometry": {"x": 1}}}))
        self.assertEqual(received[0]["timestamp"], 12.5)
        self.assertEqual(received[0]["odometry"], {"x": 1})
        self.assertIsNone(received[0]["eeg"])
        self.assertEqual(set(received[0]), set(SNAPSHOT_FIELDS))

    def test_command_uses_token_and_ack_resolves_future(self):
        client = self.make_client()
        socket = Mock()
        client._socket = socket
        client._connected.set()
        future = client.request("pause")
        sent = json.loads(socket.sendall.call_args.args[0].decode())
        self.assertEqual(sent, {"type": "command", "token": "token-with-enough-entropy", "action": "pause"})
        client.handle_line('{"type":"ack","action":"pause","ok":true,"message":"pause requested"}')
        self.assertTrue(future.result(0)["ok"])
        results = []
        client.on_ack = results.append
        client.handle_line(
            '{"type":"command_result","action":"pause","ok":true,"message":"Gazebo pause succeeded"}'
        )
        self.assertEqual(results[0]["kind"], "command_result")
        self.assertTrue(results[0]["ok"])

    def test_unavailable_socket_is_immediate_failed_future(self):
        client = self.make_client()
        future = client.request("emergency_stop")
        self.assertTrue(future.done())
        with self.assertRaises(ConnectionError):
            future.result()
        for action in ACTIONS:
            self.assertIn(action, ACTIONS)
        with self.assertRaises(ValueError):
            CompanionClient("127.0.0.2", 8765, "x" * 20)


class BackendTests(unittest.TestCase):
    def make_backend(self, companion=None, processes=None) -> StudioBackend:
        return StudioBackend(
            make_config(),
            processes=processes or FakeProcesses(),
            companion=companion or FakeCompanion(),
            auto_start_companion=False,
        )

    def test_readiness_requires_fresh_real_telemetry(self):
        backend = self.make_backend()
        self.assertFalse(backend.telemetry()["ros_ready"])
        backend.processes.start("ros", ("fake",))
        self.assertFalse(backend.telemetry()["ros_ready"], "process start must not imply readiness")
        backend._receive_snapshot(
            {
                "status": {"decision": "SAFE_STOP"},
                "odometry": {"x": 0.0},
                "front_lidar": {"ranges": [1.0]},
                "ages_s": {"status": 0.1, "odometry": 0.2, "front_lidar": 0.2},
                "connected": {"ros": True, "gazebo": True, "nodes": {"motor": True}},
            }
        )
        state = backend.telemetry()
        self.assertTrue(state["ros_ready"])
        self.assertTrue(state["gazebo_ready"])
        self.assertEqual(state["freshness"]["rear_lidar"], "unavailable")
        backend._receive_snapshot({"status": None, "ages_s": {"status": 99}})
        self.assertFalse(backend.telemetry()["ros_ready"])

    def test_integrated_commands_and_explicit_build(self):
        processes = FakeProcesses()
        backend = self.make_backend(processes=processes)
        backend.start_ros(LaunchSpec(platform="wheelchair", scenario="dropouts", seed=7))
        call = processes.calls[0]
        self.assertTrue(call["build_if_missing"])
        self.assertEqual(call["argv"][:4], ("ros2", "launch", "neurosafe_ros", "studio.launch.py"))
        self.assertIn("start_gazebo:=false", call["argv"])
        self.assertIn("scenario:=dropouts", call["argv"])
        self.assertIn("seed:=7", call["argv"])
        self.assertIn("loop:=true", call["argv"])
        self.assertIn("port:=8765", call["argv"])
        self.assertTrue(any(part.startswith("token:=") for part in call["argv"]))
        backend.build_workspace()
        self.assertEqual(processes.calls[-1]["argv"][:2], ("colcon", "build"))
        self.assertFalse(processes.calls[-1]["requires_workspace"])

    def test_start_all_uses_single_owned_studio_launch(self):
        processes = FakeProcesses()
        backend = self.make_backend(processes=processes)
        backend.start_all(LaunchSpec(world="terrain"))
        call = processes.calls[0]
        self.assertEqual(call["name"], "studio")
        self.assertIn("start_gazebo:=true", call["argv"])
        self.assertIn("world_file:=neurosafe_terrain_world.sdf", call["argv"])
        self.assertIn("profile:=none", call["argv"])
        self.assertNotIn("profile:=", call["argv"])
        self.assertTrue(call["build_if_missing"])

    def test_eeg_replay_requires_csv_and_uses_actual_path(self):
        backend = self.make_backend()
        with self.assertRaises(ConfigurationError):
            backend.start_ros(LaunchSpec(mode="eeg_replay"))
        backend.start_ros(LaunchSpec(mode="eeg_replay", predictions_csv="/tmp/my predictions.csv", seed=3))
        argv = backend.processes.calls[0]["argv"]
        self.assertIn("mode:=eeg", argv)
        self.assertIn("predictions_csv:=/tmp/my predictions.csv", argv)
        self.assertIn("seed:=3", argv)
        self.assertIn("loop:=false", argv)

    def test_emergency_fallback_publishes_real_bool_once(self):
        processes = FakeProcesses()
        backend = self.make_backend(companion=FakeCompanion("offline"), processes=processes)
        future = backend.emergency_stop()
        call = processes.calls[-1]
        self.assertEqual(
            call["argv"],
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
                "{data: true}",
            ),
        )
        self.assertFalse(call["requires_workspace"])
        call["on_exit"](None, 0)
        self.assertTrue(future.result(0)["ok"])

    def test_release_fallback_and_successful_socket_ack(self):
        processes = FakeProcesses()
        backend = self.make_backend(companion=FakeCompanion("timeout"), processes=processes)
        future = backend.release_emergency_stop()
        self.assertEqual(processes.calls[-1]["argv"][-1], "{data: false}")
        processes.calls[-1]["on_exit"](None, 1)
        self.assertFalse(future.result(0)["ok"])
        processes.calls.clear()
        backend = self.make_backend(companion=FakeCompanion("ok"), processes=processes)
        self.assertTrue(backend.emergency_stop().result(0)["ok"])
        self.assertEqual(processes.calls, [])

    def test_stop_all_cancels_experiment_before_stopping_processes(self):
        processes = FakeProcesses()
        backend = self.make_backend(processes=processes)
        backend.experiments.stop = Mock()
        self.assertTrue(backend.stop_all())
        backend.experiments.stop.assert_called_once_with()
        processes.stop_all.assert_called_once_with()

    def test_open_streamlit_is_loopback(self):
        processes = FakeProcesses()
        backend = self.make_backend(processes=processes)
        backend.open_streamlit(open_browser=False)
        argv = processes.calls[0]["argv"]
        self.assertIn("127.0.0.1", argv)
        self.assertIn("8501", argv)
        self.assertEqual(processes.calls[0]["cwd"], backend.config.workspace_wsl)


if __name__ == "__main__":
    unittest.main()
