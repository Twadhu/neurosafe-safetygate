"""Regression tests for stale, replayed and absent channel evidence."""

import math

import pytest

from neurosafe.channels import EEG, VOICE
from neurosafe.fusion_study import COMMANDS
from neurosafe.guard import GuardedGate
from neurosafe.models import Command, Decision, Prediction, RobotContext
from neurosafe.ros_adapter import CHANNEL_MAX_AGE_S, fresh_value, parse_channel_readings
from neurosafe.safety_gate import SafetyGateConfig
from neurosafe.spiking_brain import BrainConfig, StreamingBrain

NOW = 5000.0


def probabilities(command=Command.FORWARD, strength=0.9):
    rest = (1.0 - strength) / (len(COMMANDS) - 1)
    return {item: strength if item == command else rest for item in COMMANDS}


def channel_payload(created_at, channels=None):
    raw = channels if channels is not None else {
        EEG: {command.value: value for command, value in probabilities().items()}
    }
    return {"created_at": created_at, "channels": raw}


def test_channel_message_age_boundary_and_stale_rejection():
    readings, rejected, stamp = parse_channel_readings(
        channel_payload(NOW - 0.2), now=NOW
    )
    assert EEG in readings and rejected == () and stamp == NOW - 0.2
    parse_channel_readings(channel_payload(NOW - CHANNEL_MAX_AGE_S), now=NOW)
    with pytest.raises(ValueError, match="stale"):
        parse_channel_readings(
            channel_payload(NOW - CHANNEL_MAX_AGE_S - 0.01), now=NOW
        )
    with pytest.raises(ValueError, match="stale"):
        parse_channel_readings(channel_payload(NOW - 0.6), now=NOW, max_age_s=0.5)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_channel_age_limits_are_rejected(bad):
    with pytest.raises(ValueError):
        parse_channel_readings(channel_payload(NOW), now=NOW, max_age_s=bad)


def test_future_and_non_finite_channel_timestamps_are_rejected():
    for stamp in (NOW + 5.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            parse_channel_readings(channel_payload(stamp), now=NOW)


def test_fresh_value_expires_and_rejects_future_or_non_finite_sensor_times():
    assert fresh_value(2.0, 100.0, 100.3, 0.5) == 2.0
    assert fresh_value(2.0, 100.0, 100.5, 0.5) == 2.0
    assert fresh_value(2.0, 100.0, 100.51, 0.5) is None
    assert fresh_value(2.0, 100.0, 99.0, 0.5) is None
    assert fresh_value(2.0, 100.0, 100.1, -0.1) is None
    assert fresh_value(2.0, 100.0, 100.1, float("inf")) is None
    assert fresh_value(None, 100.0, 100.1, 0.5) is None
    assert fresh_value(2.0, None, 100.1, 0.5) is None
    for odd in (float("nan"), float("inf"), float("-inf")):
        assert fresh_value(odd, 100.0, 100.1, 0.5) is None
        assert fresh_value(2.0, odd, 100.1, 0.5) is None
        assert fresh_value(2.0, 100.0, odd, 0.5) is None


def test_back_requires_fresh_rear_lidar_and_stops_on_dropout():
    gate = GuardedGate.from_options(SafetyGateConfig(), channel_policy=True)
    back = Prediction(
        Command.BACK,
        {Command.BACK: 0.99, Command.STOP: 0.01},
        NOW,
    )
    decisions = []
    for age in (0.1, 0.4, 0.9, 5.0, 0.1):
        rear = fresh_value(2.0, 100.0, 100.0 + age, 0.5)
        context = RobotContext(
            obstacle_distance_m=3.0,
            rear_obstacle_distance_m=rear,
            now=NOW,
        )
        decisions.append(gate.evaluate(back, context, (EEG, VOICE)).decision)
    assert decisions == [
        Decision.EXECUTE,
        Decision.EXECUTE,
        Decision.SAFE_STOP,
        Decision.SAFE_STOP,
        Decision.EXECUTE,
    ]


def test_brain_drops_stale_and_future_frames():
    brain = StreamingBrain((EEG,), seed=1)
    assert brain.push({EEG: probabilities()}, NOW, observed_at=NOW - 10.0) is None
    assert brain.push({EEG: probabilities()}, NOW, observed_at=NOW + 5.0) is None
    assert brain._readings == [] and brain._times == []


def test_brain_does_not_append_empty_or_wholly_invalid_frames():
    brain = StreamingBrain((EEG, VOICE), seed=1)
    assert brain.push({}, NOW) is None
    assert brain.push({EEG: {}}, NOW + 0.01) is None
    assert brain.push(
        {EEG: {command: float("nan") for command in COMMANDS}},
        NOW + 0.02,
    ) is None
    assert brain._readings == [] and brain._active == [] and brain._times == []


def test_empty_frame_cannot_trigger_a_decision_from_buffered_evidence():
    brain = StreamingBrain(
        (EEG,), config=BrainConfig(decision_rate_hz=50.0, decision_margin_hz=40.0), seed=2
    )
    ambiguous = {command: 1.0 / len(COMMANDS) for command in COMMANDS}
    assert brain.push({EEG: ambiguous}, NOW) is None
    assert len(brain._readings) == 1
    assert brain.push({}, NOW + 0.01) is None
    assert brain._readings == [] and brain._active == [] and brain._times == []
    # A valid frame older than the empty frame is also out of order.
    assert brain.push({EEG: ambiguous}, NOW + 0.02, observed_at=NOW) is None
    assert brain._readings == []


def test_brain_rejects_duplicate_and_out_of_order_frames_even_after_buffer_reset():
    brain = StreamingBrain(
        (EEG,),
        config=BrainConfig(decision_rate_hz=50.0, decision_margin_hz=40.0),
        seed=1,
    )
    ambiguous = {command: 1.0 / len(COMMANDS) for command in COMMANDS}
    assert brain.push({EEG: ambiguous}, NOW, observed_at=NOW - 0.2) is None
    assert len(brain._readings) == 1
    assert brain.push({EEG: ambiguous}, NOW, observed_at=NOW - 0.2) is None
    assert brain._readings == []  # duplicate input flushes accumulated evidence
    assert brain.push({EEG: ambiguous}, NOW, observed_at=NOW - 0.3) is None
    assert brain._readings == []
    brain.reset()
    assert brain.push({EEG: ambiguous}, NOW, observed_at=NOW - 0.2) is None
    assert brain._readings == []


def test_live_brain_window_matches_the_safety_gate_timeout():
    timeout_s = SafetyGateConfig().command_timeout_ms / 1000.0
    brain = StreamingBrain(
        (EEG,),
        config=BrainConfig(decision_rate_hz=50.0, decision_margin_hz=40.0),
        max_evidence_age_s=timeout_s,
    )
    ambiguous = {command: 1.0 / len(COMMANDS) for command in COMMANDS}
    assert brain.push({EEG: ambiguous}, NOW, observed_at=NOW - timeout_s - 0.01) is None
    assert brain._readings == []
    assert brain.push({EEG: ambiguous}, NOW, observed_at=NOW - timeout_s + 0.01) is None
    assert all(NOW - stamp <= timeout_s for stamp in brain._times)


def test_brain_expires_old_buffered_frames_and_bounds_memory():
    brain = StreamingBrain(
        (EEG,),
        config=BrainConfig(decision_rate_hz=50.0, decision_margin_hz=40.0),
        seed=2,
        max_evidence_age_s=1.0,
    )
    ambiguous = {command: 1.0 / len(COMMANDS) for command in COMMANDS}
    assert brain.push({EEG: ambiguous}, NOW) is None
    assert len(brain._readings) == 1
    assert brain.push({EEG: ambiguous}, NOW + 5.0) is None
    assert len(brain._readings) == 1 and brain._times == [NOW + 5.0]

    bounded = StreamingBrain(
        (EEG,),
        config=BrainConfig(decision_rate_hz=50.0, decision_margin_hz=40.0),
        seed=3,
        max_evidence_age_s=1000.0,
        max_frames=5,
    )
    for step in range(40):
        bounded.push({EEG: ambiguous}, NOW + step * 0.01)
    assert len(bounded._readings) <= 5


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_brain_rejects_invalid_evidence_limits(bad):
    with pytest.raises(ValueError):
        StreamingBrain((EEG,), max_evidence_age_s=bad)
    with pytest.raises(ValueError):
        StreamingBrain((EEG,), max_frames=0)


def test_brain_rejects_non_finite_timestamps():
    brain = StreamingBrain((EEG,), seed=1)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            brain.push({EEG: probabilities()}, bad)
        with pytest.raises(ValueError):
            brain.push({EEG: probabilities()}, NOW, observed_at=bad)


def test_prediction_retains_the_time_of_the_evidence():
    brain = StreamingBrain((EEG, VOICE), seed=1)
    prediction = None
    for step in range(8):
        stamp = NOW - 0.4 + step * 0.01
        prediction = brain.push(
            {EEG: probabilities(strength=0.95), VOICE: probabilities(strength=0.95)},
            NOW,
            observed_at=stamp,
        )
        if prediction is not None:
            break
    assert prediction is not None
    assert prediction.created_at < NOW


def test_safety_gate_uses_its_stricter_500ms_timeout_after_parser_accepts_message():
    # The parser's 1 s transport-age limit is not permission to execute a 0.6 s old command.
    readings, _, stamp = parse_channel_readings(
        channel_payload(
            NOW - 0.6,
            {
                EEG: {key.value: value for key, value in probabilities(strength=0.95).items()},
                VOICE: {key.value: value for key, value in probabilities(strength=0.95).items()},
            },
        ),
        now=NOW,
    )
    assert EEG in readings and VOICE in readings
    prediction = Prediction(Command.FORWARD, probabilities(strength=0.95), stamp)
    gate = GuardedGate.from_options(SafetyGateConfig(), channel_policy=True)
    result = gate.evaluate(
        prediction,
        RobotContext(obstacle_distance_m=3.0, now=NOW),
        (EEG, VOICE),
    )
    assert result.decision == Decision.SAFE_STOP
    assert "stale_command" in result.reasons


def test_invalid_rear_clearance_is_never_treated_as_clear():
    gate = GuardedGate.from_options(SafetyGateConfig(), channel_policy=True)
    back = Prediction(
        Command.BACK,
        {Command.BACK: 0.99, Command.STOP: 0.01},
        NOW,
    )
    for bad in (math.nan, -1.0):
        context = RobotContext(
            obstacle_distance_m=3.0,
            rear_obstacle_distance_m=bad,
            now=NOW,
        )
        assert gate.evaluate(back, context, (EEG,)).decision != Decision.EXECUTE
