"""Reviewed motor-learning integration through a ROS-free NeuromorphicMotorNode mock."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar
from unittest.mock import Mock

import pytest

from neurosafe.embodied.context import ContextLibrary, ContextRecord
from neurosafe.embodied.controller import MotorController
from neurosafe.learning_manager import LearningManager, MissionOutcome
from neurosafe.models import Command


class FakeMessage:
    def __init__(self, data=None):
        self.data = data


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class FakeNode:
    overrides: ClassVar[dict[str, object]] = {}

    def __init__(self, _name):
        self.parameters = {}
        self.publishers = {}
        self.subscriptions = {}
        self.timers = []
        self.logs = []

    def declare_parameter(self, name, default):
        self.parameters[name] = SimpleNamespace(value=self.overrides.get(name, default))

    def get_parameter(self, name):
        return self.parameters[name]

    def create_publisher(self, _message_type, topic, _qos):
        publisher = FakePublisher()
        self.publishers[topic] = publisher
        return publisher

    def create_subscription(self, _message_type, topic, callback, qos):
        subscription = SimpleNamespace(callback=callback, qos=qos)
        self.subscriptions[topic] = subscription
        return subscription

    def create_timer(self, period, callback):
        timer = SimpleNamespace(period=period, callback=callback)
        self.timers.append(timer)
        return timer

    def get_logger(self):
        return SimpleNamespace(
            info=lambda message: self.logs.append(("info", message)),
            warning=lambda message: self.logs.append(("warning", message)),
            error=lambda message: self.logs.append(("error", message)),
        )

    def destroy_node(self):
        pass


def new_motor():
    motor = MotorController("adaptive-spiking")
    motor.library = ContextLibrary()
    return motor


@pytest.fixture
def motor_ros(monkeypatch):
    rclpy = ModuleType("rclpy")
    rclpy.init = lambda args=None: None
    rclpy.spin = lambda _node: None
    rclpy.shutdown = lambda: None
    rclpy_node = ModuleType("rclpy.node")
    rclpy_node.Node = FakeNode
    rclpy_qos = ModuleType("rclpy.qos")
    rclpy_qos.qos_profile_sensor_data = object()
    rclpy_qos.QoSProfile = lambda depth, reliability, durability: SimpleNamespace(
        depth=depth, reliability=reliability, durability=durability
    )
    rclpy_qos.ReliabilityPolicy = SimpleNamespace(RELIABLE="reliable")
    rclpy_qos.DurabilityPolicy = SimpleNamespace(TRANSIENT_LOCAL="transient_local")

    modules = {
        "rclpy": rclpy,
        "rclpy.node": rclpy_node,
        "rclpy.qos": rclpy_qos,
    }
    message_types = {
        "geometry_msgs": {"Twist": type("Twist", (), {})},
        "nav_msgs": {"Odometry": type("Odometry", (), {})},
        "sensor_msgs": {"LaserScan": type("LaserScan", (), {})},
        "std_msgs": {
            "String": type("String", (FakeMessage,), {}),
            "Bool": type("Bool", (FakeMessage,), {}),
        },
    }
    for package, messages in message_types.items():
        modules[package] = ModuleType(package)
        modules[f"{package}.msg"] = ModuleType(f"{package}.msg")
        for name, message_type in messages.items():
            setattr(modules[f"{package}.msg"], name, message_type)
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    module_path = (
        Path(__file__).parents[1]
        / "ros2_ws/src/neurosafe_ros/neurosafe_ros/neuromorphic_motor_node.py"
    )
    spec = importlib.util.spec_from_file_location("_motor_learning_ros_test", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module,
        "build_motor_controller",
        lambda *_args, **_kwargs: (new_motor(), "mock"),
    )
    FakeNode.overrides = {}
    return module, modules["std_msgs.msg"].String, modules["std_msgs.msg"].Bool


def make_node(motor_ros, **overrides):
    module, _, _ = motor_ros
    FakeNode.overrides = dict(overrides)
    return module.NeuromorphicMotorNode()


def outcome(**changes):
    payload = {
        "reviewed": True,
        "completed": True,
        "collisions": 0,
        "margin_violations": 0,
        "safety_violations": 0,
        "samples": 100,
    }
    payload.update(changes)
    return payload


def send_outcome(node, string_type, payload):
    message = string_type()
    message.data = json.dumps(payload)
    node.on_learning_outcome(message)


def set_learned_state(motor, *, weight, forward, turn, context_forward):
    motor.network.plasticity.weights["advance"] = weight
    motor.models["base"].forward = forward
    motor.models["base"].turn = turn
    motor.library.contexts = [
        ContextRecord("ctx0", 1.0, 1.0, ticks=10, visits=3),
        ContextRecord("ctx1", context_forward, 0.8, ticks=8, visits=2),
    ]


def test_constructor_restores_only_motor_learning_targets(motor_ros, tmp_path):
    checkpoint = tmp_path / "motor-memory"
    source = new_motor()
    set_learned_state(source, weight=1.12, forward=0.65, turn=0.75, context_forward=0.7)
    manager = LearningManager(checkpoint)
    committed = manager.commit(
        MissionOutcome(True, 0, 0, 0, 100),
        plasticity=source.network.plasticity,
        body_models=source.models,
        context_library=source.library,
    )
    assert committed.committed

    node = make_node(motor_ros, learning_checkpoint_path=str(checkpoint))
    assert node.learning_status.startswith("warm")
    assert set(node._learning_targets()) == {"plasticity", "body_models", "context_library"}
    assert node.motor.network.plasticity.weights["advance"] == 1.12
    assert node.motor.network.plasticity.update_count == 0
    assert not any(node.motor.network.plasticity.eligibility.values())
    assert node.motor.models["base"].forward == 0.65
    assert node.motor.models["base"].turn == 0.75
    restored_contexts = [
        (row.name, row.forward, row.turn, row.visits) for row in node.motor.library.contexts
    ]
    assert restored_contexts == [
        ("ctx0", 1.0, 1.0, 3),
        ("ctx1", 0.7, 0.8, 2),
    ]
    assert all(row.ticks == 0 for row in node.motor.library.contexts)
    assert "/neurosafe/learning/mission_outcome" in node.subscriptions
    assert "/neurosafe/learning/rollback" in node.subscriptions


def test_unreviewed_or_unsafe_outcomes_never_create_or_modify_checkpoints(motor_ros, tmp_path):
    _, string_type, _ = motor_ros
    checkpoint = tmp_path / "motor-memory"
    node = make_node(motor_ros, learning_checkpoint_path=str(checkpoint))
    set_learned_state(
        node.motor, weight=1.1, forward=0.7, turn=0.8, context_forward=0.65
    )
    rejected = (
        outcome(reviewed=False),
        outcome(completed=False),
        outcome(collisions=1),
        outcome(margin_violations=1),
        outcome(safety_violations=1),
        outcome(samples=0),
    )
    for payload in rejected:
        send_outcome(node, string_type, payload)
        assert node.learning_status.startswith("rejected")
        assert not node.learning_manager.latest_path.exists()
        assert not node.learning_manager.previous_path.exists()

    send_outcome(node, string_type, outcome())
    assert node.learning_status == "accepted revision 1"
    accepted = node.learning_manager.latest_path.read_bytes()
    document = json.loads(accepted)
    snapshot = document["snapshot"]
    assert snapshot["channel_gains"] == {}
    assert snapshot["skill_weights"] == dict(node.motor.network.plasticity.weights)
    assert snapshot["skill_weights"]["advance"] == 1.1
    assert snapshot["body_gains"]["base"] == {"forward": 0.7, "turn": 0.8}
    assert snapshot["contexts"][1] == {
        "name": "ctx1",
        "forward": 0.65,
        "turn": 0.8,
        "visits": 2,
    }

    for payload in rejected:
        send_outcome(node, string_type, payload)
        assert node.learning_manager.latest_path.read_bytes() == accepted
        assert not node.learning_manager.previous_path.exists()


def test_safe_commits_and_rollback_restore_previous_motor_state(motor_ros, tmp_path):
    _, string_type, bool_type = motor_ros
    node = make_node(motor_ros, learning_checkpoint_path=str(tmp_path / "memory"))
    set_learned_state(
        node.motor, weight=1.08, forward=0.72, turn=0.82, context_forward=0.68
    )
    send_outcome(node, string_type, outcome())
    assert node.learning_status == "accepted revision 1"
    first_file = node.learning_manager.latest_path.read_bytes()

    ignored = bool_type()
    ignored.data = False
    node.on_learning_rollback(ignored)
    assert node.learning_manager.latest_path.read_bytes() == first_file
    assert node.motor.network.plasticity.weights["advance"] == 1.08
    assert node.learning_status == "accepted revision 1"

    set_learned_state(
        node.motor, weight=1.2, forward=0.6, turn=0.7, context_forward=0.55
    )
    send_outcome(node, string_type, outcome())
    assert node.learning_status == "accepted revision 2"
    assert node.learning_manager.previous_path.exists()

    rollback = bool_type()
    rollback.data = True
    node.on_learning_rollback(rollback)
    assert "rolled back" in node.learning_status
    assert node.motor.network.plasticity.weights["advance"] == 1.08
    assert node.motor.models["base"].forward == 0.72
    assert node.motor.models["base"].turn == 0.82
    assert node.motor.library.contexts[1].forward == 0.68
    assert not node.learning_manager.previous_path.exists()


def test_learning_manager_disables_unreviewed_context_autosave(
    motor_ros, tmp_path, monkeypatch
):
    module, _, _ = motor_ros
    save_context = Mock()
    monkeypatch.setattr(module, "save_context_memory", save_context)
    context_path = tmp_path / "automatic-context.json"
    node = make_node(
        motor_ros,
        learning_checkpoint_path=str(tmp_path / "reviewed-memory"),
        context_checkpoint_path=str(context_path),
        checkpoint_save_period_seconds=0.01,
    )

    assert node.learning_manager is not None
    assert len(node.timers) == 1  # only control_tick; no save_memory timer
    assert all(timer.callback != node.save_memory for timer in node.timers)
    node.save_memory()
    save_context.assert_not_called()
    assert not context_path.exists()


def test_rollback_io_failure_resets_learning_and_latches_safe_stop(
    motor_ros, tmp_path, monkeypatch
):
    _, string_type, bool_type = motor_ros
    node = make_node(motor_ros, learning_checkpoint_path=str(tmp_path / "memory"))
    set_learned_state(
        node.motor, weight=1.08, forward=0.72, turn=0.82, context_forward=0.68
    )
    send_outcome(node, string_type, outcome())
    set_learned_state(
        node.motor, weight=1.2, forward=0.6, turn=0.7, context_forward=0.55
    )
    send_outcome(node, string_type, outcome())

    original = Path.unlink

    def fail_previous(path, *args, **kwargs):
        if path == node.learning_manager.previous_path:
            raise OSError("injected unlink failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_previous)
    node.intent = Command.LEFT
    node.intent_speed_scale = 1.0
    rollback = bool_type()
    rollback.data = True
    node.on_learning_rollback(rollback)

    assert node.learning_fault
    assert node.intent is Command.STOP and node.intent_speed_scale == 0.0
    assert node.intent_received_at is None and node.latest_prediction is None
    assert node.motor.network.plasticity.weights["advance"] == 1.0
    assert node.motor.models["base"].forward == 1.0
    assert node.motor.models["base"].turn == 1.0
    assert node.learning_status.startswith("rollback failed closed")
    assert node.velocity_publisher.messages

    before = len(node.velocity_publisher.messages)
    node.control_tick()
    assert len(node.velocity_publisher.messages) == before + 1
    status = json.loads(node.status_publisher.messages[-1].data)
    assert status["motor_decision"] == "SAFE_STOP"
    assert status["motor_reason"] == "learning_rollback_failed"
    node.on_prediction(string_type())  # ignored before parsing while the fault is latched
    assert node.intent is Command.STOP


def test_emergency_subscription_receives_retained_state_without_changing_default(motor_ros):
    node = make_node(motor_ros)
    qos = node.subscriptions["/neurosafe/emergency_stop"].qos
    assert qos.depth == 1
    assert qos.reliability == "reliable"
    assert qos.durability == "transient_local"
    assert node.emergency_stop is False
