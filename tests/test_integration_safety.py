"""Cross-module fail-closed tests for fusion, policy gating, learning and actuation."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pytest

from neurosafe.channels import PolicyGate
from neurosafe.embodied.controller import MotorController
from neurosafe.embodied.world import Observation, Pose, Twist
from neurosafe.fusion_runtime import FusionRuntime
from neurosafe.intent_channels import (
    CHANNEL_NAMES,
    ChannelReading,
    prediction_payload,
)
from neurosafe.learning_manager import LearningCheckpointError, LearningSnapshot
from neurosafe.models import Command, Decision, Prediction, RobotContext
from neurosafe.safety_gate import SafetyGateConfig
from neurosafe.spiking_brain import (
    COMMANDS,
    ChannelReliability,
    SpikingDecisionCircuit,
    StreamingBrain,
)

NOW = 100.0


def probabilities(command: Command, confidence: float = 0.95) -> dict[Command, float]:
    remainder = (1.0 - confidence) / (len(COMMANDS) - 1)
    return {
        candidate: confidence if candidate == command else remainder
        for candidate in COMMANDS
    }


def prediction(
    command: Command = Command.FORWARD,
    *,
    confidence: float = 0.95,
    created_at: float = NOW,
) -> Prediction:
    return Prediction(command, probabilities(command, confidence), created_at)


def context(**changes) -> RobotContext:
    values = {
        "now": NOW,
        "obstacle_distance_m": 3.0,
        "rear_obstacle_distance_m": 3.0,
    }
    values.update(changes)
    return RobotContext(**values)


def reading(**changes) -> ChannelReading:
    values = {
        "channel": "eeg",
        "probabilities": probabilities(Command.LEFT),
        "created_at": NOW,
        "sequence": 1,
        "quality": 0.9,
        "valid": True,
        "source_id": "integration-test",
    }
    values.update(changes)
    return ChannelReading(**values)


def assert_hold(result) -> None:
    """HOLD at the command boundary means a zero-speed STOP, never residual motion."""

    assert result.decision is Decision.SAFE_STOP
    assert result.output_command is Command.STOP
    assert result.speed_scale == 0.0
    assert result.stopped


@pytest.mark.parametrize(
    ("candidate", "robot_context", "reason"),
    [
        (prediction(), context(emergency_stop=True), "emergency_stop_active"),
        (prediction(), context(obstacle_distance_m=0.1), "obstacle_too_close"),
        (prediction(created_at=NOW - 1.0), context(), "stale_command"),
        (prediction(), context(communication_ok=False), "communication_failure"),
        (
            prediction(),
            context(blocked_commands=(Command.FORWARD,)),
            "command_conflicts_with_sensor_context",
        ),
    ],
)
def test_shared_failures_hold_for_every_channel_policy(candidate, robot_context, reason):
    gate = PolicyGate()
    for sources in ((name,) for name in CHANNEL_NAMES):
        result = gate.evaluate(candidate, robot_context, sources)
        assert_hold(result)
        assert reason in result.reasons


class UnexpectedPushBrain:
    channels = CHANNEL_NAMES
    last_result = None

    def push(self, readings, now):
        raise AssertionError("rejected channel data reached the decision circuit")


def test_invalid_channel_reading_never_becomes_brain_evidence():
    runtime = FusionRuntime(UnexpectedPushBrain())

    result = runtime.ingest(
        reading(valid=False), now=NOW, received_monotonic=10.0
    )

    assert not result.accepted
    assert result.status == "rejected"
    assert result.diagnostics["reason"] == "invalid_reading"
    assert result.prediction is None
    assert result.sources == ()


class InvalidPredictionBrain:
    channels = CHANNEL_NAMES
    last_result = None

    def push(self, readings, now):
        return Prediction(Command.LEFT, {Command.LEFT: 0.8, Command.RIGHT: 0.8}, now)


def test_invalid_fused_prediction_is_not_emitted_or_executable():
    runtime = FusionRuntime(InvalidPredictionBrain())
    result = runtime.ingest(reading(), now=NOW, received_monotonic=10.0)

    assert result.accepted  # the input was valid; the fused output was not
    assert result.status == "rejected"
    assert result.diagnostics["reason"] == "invalid_brain_prediction"
    assert result.prediction is None

    invalid = Prediction(Command.LEFT, {Command.LEFT: 0.8, Command.RIGHT: 0.8}, NOW)
    with pytest.raises(ValueError, match="invalid fused prediction"):
        prediction_payload(invalid, sources=("eeg",))
    assert_hold(PolicyGate().evaluate(invalid, context(), ("eeg",)))


@pytest.mark.parametrize(
    "corrupt",
    [
        {Command.LEFT: float("nan"), Command.RIGHT: 0.0},
        {Command.LEFT: float("inf"), Command.RIGHT: 0.0},
        {Command.LEFT: -0.1, Command.RIGHT: 1.1},
    ],
)
def test_corrupt_streaming_input_is_absent_not_negative_or_nonfinite_evidence(corrupt):
    brain = StreamingBrain(("eeg",), seed=2)

    result = brain.push({"eeg": corrupt}, NOW)

    assert result is None
    assert brain.last_result is not None
    assert brain.last_result.decision.tolist() == [-1]
    assert np.count_nonzero(brain.last_result.evidence) == 0


def _conflict_block(trials: int = 8) -> np.ndarray:
    left = np.full(len(COMMANDS), 0.075)
    right = np.full(len(COMMANDS), 0.075)
    left[COMMANDS.index(Command.LEFT)] = 0.7
    right[COMMANDS.index(Command.RIGHT)] = 0.7
    return np.tile(np.array([left, right])[None, None], (trials, 3, 1, 1))


def test_balanced_channel_conflict_must_hold_not_pick_a_winner_by_noise():
    result = SpikingDecisionCircuit(seed=0).run(_conflict_block(), np.ones(2))

    assert result.decision.tolist() == [-1] * 8, (
        "equal opposing evidence produced a motion decision; conflict must remain HOLD"
    )


def test_streaming_conflict_holds_and_discards_accumulated_evidence():
    brain = StreamingBrain(("eeg", "voice"), seed=2)
    assert brain.push({"eeg": probabilities(Command.LEFT, 0.2)}, NOW) is None
    assert brain._readings  # the conflict must clear this genuinely accumulated frame

    result = brain.push(
        {
            "eeg": probabilities(Command.LEFT, 0.7),
            "voice": probabilities(Command.RIGHT, 0.7),
        },
        NOW + 0.1,
    )

    assert result is None
    assert brain.last_result is None
    assert brain._readings == [] and brain._active == []


def test_strong_stop_from_any_channel_is_explicit_and_wins_over_motion_conflict():
    brain = StreamingBrain(CHANNEL_NAMES, seed=2)

    result = brain.push(
        {
            "eeg": probabilities(Command.LEFT, 0.9),
            "voice": probabilities(Command.RIGHT, 0.9),
            "silent_speech": probabilities(Command.STOP, 0.9),
        },
        NOW,
    )

    assert result is not None
    assert result.command is Command.STOP
    assert result.created_at == NOW
    assert result.valid
    assert result.probabilities == probabilities(Command.STOP, 0.9)
    assert brain._readings == [] and brain._active == []


def test_learning_updates_and_checkpoints_cannot_change_safety_gate_configuration():
    config = SafetyGateConfig(command_timeout_ms=250, minimum_obstacle_distance_m=0.6)
    original = asdict(config)
    gate = PolicyGate(config)
    learner = ChannelReliability(CHANNEL_NAMES, rate=0.1)

    for _ in range(20):
        learner.update(1.0, [False, True, True], [True, True, True])
    assert learner.gains != dict.fromkeys(CHANNEL_NAMES, 1.0)

    snapshot = LearningSnapshot(channel_gains=dict(learner.gains))
    restored = LearningSnapshot.from_dict(snapshot.as_dict())
    assert restored.channel_gains == snapshot.channel_gains
    assert asdict(config) == original
    assert asdict(gate.config) == original

    smuggled = snapshot.as_dict()
    smuggled["execute_threshold"] = 0.0
    with pytest.raises(LearningCheckpointError):
        LearningSnapshot.from_dict(smuggled)
    assert asdict(config) == original


def test_gate_to_motor_back_path_never_becomes_forward_motion():
    gate_result = PolicyGate().evaluate(
        prediction(Command.BACK), context(), ("eeg", "voice")
    )
    assert gate_result.output_command is not Command.FORWARD

    action = MotorController("adaptive-spiking").step(
        Observation(0.0, Pose(0, 0, 0), ()),
        (4.0, 0.0),
        0.0,
        intent=gate_result.output_command,
        input_speed_scale=gate_result.speed_scale,
    )

    assert action.motion == Twist()
    assert action.motion.forward == 0.0
    if gate_result.output_command is Command.BACK:
        assert action.decision is Decision.SAFE_STOP
        assert action.reason == "reverse intent requires a rear-aware reverse controller"
