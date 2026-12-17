"""Reviewed channel learning and its ROS adapter, without requiring a ROS installation."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest

from neurosafe.channels import PolicyGate
from neurosafe.fusion_runtime import FusionRuntime
from neurosafe.intent_channels import CHANNEL_NAMES, ChannelReading
from neurosafe.learning_messages import parse_reviewed_channel_feedback
from neurosafe.models import Command, Prediction, RobotContext
from neurosafe.ros_adapter import parse_eeg_prediction_payload
from neurosafe.spiking_brain import COMMANDS, ChannelReliability


class FakeBrain:
    """Scripted StreamingBrain with the real bounded reliability learner."""

    def __init__(self, decisions=(), *, learner=None):
        self.channels = CHANNEL_NAMES
        self.calls = []
        self.decisions = list(decisions)
        self.last_result = None
        self.learner = learner or ChannelReliability(CHANNEL_NAMES)

    def push(self, readings, now):
        self.calls.append((readings, now))
        return self.decisions.pop(0) if self.decisions else None


def probabilities(command=Command.LEFT, confidence=0.9):
    rest = (1.0 - confidence) / (len(COMMANDS) - 1)
    return {candidate: confidence if candidate == command else rest for candidate in COMMANDS}


def reading(
    channel="eeg", *, command=Command.LEFT, confidence=0.9, sequence=1, created_at=100.0
):
    return ChannelReading(
        channel,
        probabilities(command, confidence),
        created_at=created_at,
        sequence=sequence,
        quality=0.9,
        valid=True,
        source_id="learning-integration-test",
    )


def decision(now=100.0):
    return Prediction(Command.LEFT, probabilities(confidence=0.8), now)


def emit_decision(runtime, channels=("eeg", "voice"), *, sequence=1):
    """Feed fresh agreeing channels and return the single scripted prediction result."""

    result = None
    for index, channel in enumerate(channels):
        now = 100.0 + (sequence - 1) + index * 0.1
        result = runtime.ingest(
            reading(channel, sequence=sequence, created_at=now),
            now=now,
            received_monotonic=10.0 + (sequence - 1) + index * 0.1,
        )
    assert result is not None and result.prediction is not None
    return result


def test_feedback_is_decision_scoped_single_shot_and_supports_confirm_and_undo():
    brain = FakeBrain([None, decision(now=100.1), None, decision(now=100.1)])
    brain.learner.gains.update(eeg=0.8, voice=0.8)
    runtime = FusionRuntime(brain)

    first = emit_decision(runtime)
    assert first.diagnostics["decision_id"] == 1
    confirmed = runtime.apply_feedback(1.0, decision_id=1)
    assert confirmed == {
        "applied": True,
        "updated": True,
        "decision_id": 1,
        "reason": "feedback_applied",
        "channel_updates": 1,
    }
    assert brain.learner.gains["eeg"] > 0.8
    after_confirm = dict(brain.learner.gains)

    duplicate = runtime.apply_feedback(-1.0, decision_id=1)
    assert not duplicate["applied"] and not duplicate["updated"]
    assert duplicate["reason"] == "duplicate_feedback"
    unknown = runtime.apply_feedback(1.0, decision_id=99)
    assert not unknown["applied"] and unknown["reason"] == "stale_or_unknown_decision"
    assert brain.learner.updates == 1 and brain.learner.gains == after_confirm

    second = emit_decision(runtime, sequence=2)
    assert second.diagnostics["decision_id"] == 2
    old = runtime.apply_feedback(1.0, decision_id=1)
    assert not old["applied"] and old["reason"] == "stale_or_unknown_decision"
    undone = runtime.apply_feedback(-1.0, decision_id=2)
    assert undone["applied"] and undone["updated"] and undone["channel_updates"] == 2
    assert brain.learner.updates == 2
    assert brain.learner.gains["eeg"] < after_confirm["eeg"]
    assert brain.learner.gains["voice"] < after_confirm["voice"]


def test_one_active_channel_is_insufficient_and_cannot_be_replayed():
    brain = FakeBrain([decision()])
    runtime = FusionRuntime(brain)
    result = emit_decision(runtime, channels=("eeg",))
    assert result.diagnostics["decision_id"] == 1

    feedback = runtime.apply_feedback(1.0, decision_id=1)
    assert feedback["applied"] and not feedback["updated"]
    assert feedback["reason"] == "insufficient_channels"
    assert feedback["channel_updates"] == 0 and brain.learner.updates == 0
    repeated = runtime.apply_feedback(1.0, decision_id=1)
    assert repeated["reason"] == "duplicate_feedback" and brain.learner.updates == 0

    empty = FusionRuntime(FakeBrain()).apply_feedback(1.0, decision_id=1)
    assert empty["reason"] == "no_decision" and not empty["applied"]


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        {"reviewed": False, "decision_id": 1, "reward": 1.0},
        {"reviewed": True, "decision_id": 0, "reward": 1.0},
        {"reviewed": True, "decision_id": True, "reward": 1.0},
        {"reviewed": True, "decision_id": 1, "reward": True},
        {"reviewed": True, "decision_id": 1, "reward": 1.1},
        {"reviewed": True, "decision_id": 1, "reward": float("nan")},
        {"reviewed": True, "decision_id": 1, "reward": 1.0, "raw_eeg": [1]},
        {"reviewed": True, "decision_id": 1},
    ],
)
def test_channel_feedback_parser_requires_exact_reviewed_schema(payload):
    with pytest.raises((TypeError, ValueError)):
        parse_reviewed_channel_feedback(payload)
    assert parse_reviewed_channel_feedback(
        {"reviewed": True, "decision_id": 1, "reward": -1}
    ) == (1, -1.0)


class FakeMessage:
    def __init__(self, data=None):
        self.data = data


class FakePublisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)

    @property
    def payloads(self):
        return [json.loads(message.data) for message in self.messages]


class FakeNode:
    """Small rclpy.node.Node substitute recording parameters, topics and callbacks."""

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

    def create_subscription(self, _message_type, topic, callback, _qos):
        subscription = SimpleNamespace(topic=topic, callback=callback)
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


@pytest.fixture
def fusion_ros(monkeypatch):
    rclpy = ModuleType("rclpy")
    rclpy.init = lambda args=None: None
    rclpy.spin = lambda _node: None
    rclpy.shutdown = lambda: None
    rclpy_node = ModuleType("rclpy.node")
    rclpy_node.Node = FakeNode
    std_msgs = ModuleType("std_msgs")
    std_msgs_msg = ModuleType("std_msgs.msg")
    std_msgs_msg.String = type("String", (FakeMessage,), {})
    std_msgs_msg.Bool = type("Bool", (FakeMessage,), {})
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.node", rclpy_node)
    monkeypatch.setitem(sys.modules, "std_msgs", std_msgs)
    monkeypatch.setitem(sys.modules, "std_msgs.msg", std_msgs_msg)

    module_path = (
        Path(__file__).parents[1]
        / "ros2_ws/src/neurosafe_ros/neurosafe_ros/fusion_node.py"
    )
    spec = importlib.util.spec_from_file_location("_fusion_learning_ros_test", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    FakeNode.overrides = {}
    return module, std_msgs_msg.String, std_msgs_msg.Bool


def make_node(fusion_ros, **overrides):
    module, _, _ = fusion_ros
    FakeNode.overrides = dict(overrides)
    return module.FusionNode()


def use_scripted_brain(node, decisions):
    # Preserve the learner on which a checkpoint-enabled constructor performed its restore.
    learner = node.runtime.brain.learner
    node.runtime = FusionRuntime(FakeBrain(decisions, learner=learner), node.runtime.config)


def node_send(node, string_type, topic, payload):
    callback = node.subscriptions[topic].callback
    message = string_type()
    message.data = json.dumps(payload) if isinstance(payload, dict) else payload
    callback(message)


def node_emit_decision(node, string_type):
    """Drive the real ROS channel callbacks while the scripted brain emits one decision."""

    for index, channel in enumerate(("eeg", "voice")):
        now = time.time()
        payload = reading(channel, created_at=now).to_json()
        message = string_type()
        message.data = payload
        node.on_channel(channel, message)
    assert not node.prediction_publisher.messages  # channel callbacks only buffer evidence
    node.flush()
    statuses = node.status_publisher.payloads
    assert statuses[-1]["status"] == "prediction"
    assert statuses[-1]["diagnostics"]["decision_id"] == 1
    return statuses[-1]


def reviewed_outcome(**changes):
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


def test_ros_feedback_subscription_is_always_present_and_uses_strict_reviewed_json(fusion_ros):
    _, string_type, _ = fusion_ros
    node = make_node(fusion_ros, learning_checkpoint_path="")
    assert node.learning_manager is None
    assert "/neurosafe/learning/channel_feedback" in node.subscriptions
    assert "/neurosafe/learning/mission_outcome" not in node.subscriptions
    assert "/neurosafe/learning/rollback" not in node.subscriptions

    use_scripted_brain(node, [decision(now=time.time())])
    node_emit_decision(node, string_type)
    node_send(
        node,
        string_type,
        "/neurosafe/learning/channel_feedback",
        {"reviewed": True, "decision_id": 1, "reward": -1.0},
    )
    assert node.runtime.brain.learner.updates == 1
    feedback_status = node.status_publisher.payloads[-1]
    feedback = feedback_status["feedback"]
    assert feedback_status["status"] == "channel_feedback"
    assert feedback["applied"] and feedback["updated"]
    assert feedback["decision_id"] == 1
    assert feedback["reason"] == "feedback_applied"
    assert feedback["channel_updates"] == 1
    assert feedback_status["learning_memory_enabled"] is False

    node_send(
        node,
        string_type,
        "/neurosafe/learning/channel_feedback",
        {"reviewed": True, "decision_id": 1, "reward": 1.0},
    )
    assert node.runtime.brain.learner.updates == 1
    duplicate_status = node.status_publisher.payloads[-1]
    assert duplicate_status["feedback"]["reason"] == "duplicate_feedback"
    assert duplicate_status["accepted"] is False

    node_send(
        node,
        string_type,
        "/neurosafe/learning/channel_feedback",
        {"reviewed": False, "decision_id": 1, "reward": 1.0},
    )
    assert node.runtime.brain.learner.updates == 1
    rejected = node.status_publisher.payloads[-1]
    assert rejected["status"] == "channel_feedback"
    assert rejected["reason"] == "malformed_feedback"
    assert rejected["accepted"] is False


def assert_status_matches_learning_state(node):
    assert node.status_publisher.messages
    payload = node.status_publisher.payloads[-1]
    assert payload["learning_memory_status"] == node.learning_status


def test_ros_checkpoint_commits_only_reviewed_safe_outcomes_and_rolls_back(
    fusion_ros, tmp_path
):
    _, string_type, bool_type = fusion_ros
    checkpoint = tmp_path / "fusion-reliability"
    node = make_node(fusion_ros, learning_checkpoint_path=str(checkpoint))
    assert node.learning_manager is not None
    assert node.learning_status.startswith("cold")
    assert "/neurosafe/learning/channel_feedback" in node.subscriptions
    assert "/neurosafe/learning/mission_outcome" in node.subscriptions
    assert "/neurosafe/learning/rollback" in node.subscriptions
    assert not node.learning_manager.latest_path.exists()  # no unreviewed startup save

    learner = node.runtime.brain.learner
    learner.gains.update(eeg=0.8, voice=0.9, silent_speech=1.0)
    node_send(
        node,
        string_type,
        "/neurosafe/learning/mission_outcome",
        reviewed_outcome(),
    )
    assert node.learning_manager.latest_path.exists()
    assert node.learning_status == "accepted revision 1"
    assert_status_matches_learning_state(node)
    accepted_first = node.learning_manager.latest_path.read_bytes()
    document = json.loads(accepted_first)
    assert document["snapshot"]["channel_gains"] == {
        "eeg": 0.8,
        "voice": 0.9,
        "silent_speech": 1.0,
    }
    assert document["snapshot"]["skill_weights"] == {}
    assert document["snapshot"]["body_gains"] == {}
    assert document["snapshot"]["contexts"] == []

    for rejected in (
        reviewed_outcome(reviewed=False),
        reviewed_outcome(completed=False),
        reviewed_outcome(collisions=1),
        reviewed_outcome(margin_violations=1),
        reviewed_outcome(safety_violations=1),
        reviewed_outcome(samples=0),
    ):
        node_send(
            node,
            string_type,
            "/neurosafe/learning/mission_outcome",
            rejected,
        )
        assert node.learning_manager.latest_path.read_bytes() == accepted_first
        assert node.learning_status.startswith("rejected")
        assert_status_matches_learning_state(node)

    learner.gains.update(eeg=0.6, voice=0.7)
    node_send(
        node,
        string_type,
        "/neurosafe/learning/mission_outcome",
        reviewed_outcome(),
    )
    assert node.learning_status == "accepted revision 2"
    assert node.learning_manager.previous_path.exists()
    rollback = bool_type()
    rollback.data = True
    node.subscriptions["/neurosafe/learning/rollback"].callback(rollback)
    assert learner.gains == {"eeg": 0.8, "voice": 0.9, "silent_speech": 1.0}
    assert "rolled back" in node.learning_status
    assert_status_matches_learning_state(node)

    # A fresh adapter warm-starts reliability only and exposes that status.
    restored = make_node(fusion_ros, learning_checkpoint_path=str(checkpoint))
    assert restored.learning_status.startswith("warm")
    assert restored.runtime.brain.learner.gains == learner.gains
    assert restored.runtime.brain.learner.updates == 0


def test_ros_rollback_false_is_a_noop(fusion_ros, tmp_path):
    _, string_type, bool_type = fusion_ros
    checkpoint = tmp_path / "reliability"
    node = make_node(fusion_ros, learning_checkpoint_path=str(checkpoint))
    node.runtime.brain.learner.gains["eeg"] = 0.8
    node_send(
        node,
        string_type,
        "/neurosafe/learning/mission_outcome",
        reviewed_outcome(),
    )
    before = node.learning_manager.latest_path.read_bytes()
    rollback = bool_type()
    rollback.data = False
    node.subscriptions["/neurosafe/learning/rollback"].callback(rollback)
    assert node.learning_manager.latest_path.read_bytes() == before
    assert node.runtime.brain.learner.gains["eeg"] == 0.8


def test_ros_rollback_io_failure_resets_gains_and_revokes_motion(
    fusion_ros, monkeypatch, tmp_path
):
    _, string_type, bool_type = fusion_ros
    node = make_node(fusion_ros, learning_checkpoint_path=str(tmp_path / "channel-memory"))
    checkpoint = node.learning_manager.directory
    learner = node.runtime.brain.learner
    learner.gains["eeg"] = 0.8
    node_send(node, string_type, "/neurosafe/learning/mission_outcome", reviewed_outcome())
    learner.gains["eeg"] = 0.6
    node_send(node, string_type, "/neurosafe/learning/mission_outcome", reviewed_outcome())
    node._last_output_command = Command.LEFT
    node._last_output_decision_id = 1

    original = Path.unlink

    def fail_previous(path, *args, **kwargs):
        if path == checkpoint / "previous.json":
            raise OSError("injected unlink failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", fail_previous)
    rollback = bool_type()
    rollback.data = True
    node.on_learning_rollback(rollback)

    assert node.learning_fault
    assert all(gain == 1.0 for gain in learner.gains.values())
    assert node.prediction_publisher.payloads[-1]["command"] == "STOP"
    assert node.prediction_publisher.payloads[-1]["status"] == "learning_rollback_failed"
    node._batch_pending = True
    node.flush()
    assert node.prediction_publisher.payloads[-1]["command"] == "STOP"


def node_send_command(node, string_type, channel, command, created_at):
    message = string_type()
    message.data = reading(channel, command=command, created_at=created_at).to_json()
    node.on_channel(channel, message)


@pytest.mark.parametrize("order", [("eeg", "voice"), ("voice", "eeg")])
def test_ros_simultaneous_conflict_has_no_motor_message_in_either_order(
    fusion_ros, order
):
    _, string_type, _ = fusion_ros
    node = make_node(fusion_ros, learning_checkpoint_path="")
    created_at = time.time()
    commands = {"eeg": Command.LEFT, "voice": Command.RIGHT}

    node_send_command(node, string_type, order[0], commands[order[0]], created_at)
    # A motor control tick here is safe: no fused prediction exists before the batch flush.
    assert node.prediction_publisher.messages == []
    node_send_command(node, string_type, order[1], commands[order[1]], created_at)
    assert node.prediction_publisher.messages == []
    node.flush()

    assert node.prediction_publisher.messages == []
    status = node.status_publisher.payloads[-1]
    assert status["status"] == "conflict"
    assert status["diagnostics"]["reason"] == "conflicting_motion"
    assert status["diagnostics"]["stream_override"] == "conflict"


@pytest.mark.parametrize("order", [("eeg", "voice"), ("voice", "eeg")])
def test_ros_late_conflict_publishes_valid_stop_revocation(fusion_ros, order):
    _, string_type, _ = fusion_ros
    node = make_node(fusion_ros, learning_checkpoint_path="")
    use_scripted_brain(node, [decision(now=time.time())])
    node_emit_decision(node, string_type)
    published = node.prediction_publisher.payloads
    assert published[-1]["command"] == "LEFT"
    assert published[-1]["decision_id"] == 1

    # Switch to the real conflict guard after one earlier motion decision was published.
    node.runtime = FusionRuntime(seed=3)
    created_at = time.time()
    commands = {"eeg": Command.LEFT, "voice": Command.RIGHT}
    for channel in order:
        node_send_command(node, string_type, channel, commands[channel], created_at)
    assert len(node.prediction_publisher.messages) == 1
    node.flush()

    revocation = node.prediction_publisher.payloads[-1]
    assert revocation["command"] == "STOP"
    assert revocation["status"] == "conflict_revocation"
    assert revocation["revokes_decision_id"] == 1
    assert revocation["probabilities"]["STOP"] == 1.0
    assert sum(revocation["probabilities"].values()) == pytest.approx(1.0)
    parsed = parse_eeg_prediction_payload(revocation, now=time.time())
    gated = PolicyGate().evaluate(
        parsed,
        RobotContext(now=time.time(), obstacle_distance_m=3.0),
        revocation["sources"],
    )
    assert gated.output_command is Command.STOP
    assert node.runtime.apply_feedback(1.0, decision_id=1)["reason"] == "no_decision"
