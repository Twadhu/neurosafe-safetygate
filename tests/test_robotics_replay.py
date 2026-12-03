from neurosafe.robotics.kinematics import neutral_pose
from neurosafe.robotics.replay import replay_signal
from neurosafe.robotics.signals import SignalEvent, SignalSequence
from neurosafe.safety_gate import SafetyGateConfig


def test_replay_moves_robot_and_applies_restrict_and_safe_stop_decisions():
    sequence = SignalSequence(
        signal_id="safety-test",
        name="Safety replay",
        description="Test confidence and obstacle gating",
        source_type="test",
        events=(
            SignalEvent(0.0, "LEFT_ARM_REACH", confidence=0.96, duration_s=0.5),
            SignalEvent(1.0, "CLOSE_LEFT_HAND", confidence=0.68, duration_s=0.5),
            SignalEvent(2.0, "RIGHT_ARM_REACH", confidence=0.42, duration_s=0.5),
            SignalEvent(
                3.0,
                "CLOSE_RIGHT_HAND",
                confidence=0.98,
                duration_s=0.5,
                obstacle_distance_m=0.1,
            ),
            SignalEvent(4.0, "SAFE_STOP", confidence=0.99, duration_s=0.5),
        ),
    )
    result = replay_signal(
        sequence,
        fps=8,
        gate_config=SafetyGateConfig(
            execute_threshold=0.8,
            restrict_threshold=0.6,
            maximum_entropy=0.99,
            minimum_obstacle_distance_m=0.35,
        ),
    )

    assert len(result.frames) > 20
    assert len(result.events) == 5
    assert result.events[0].decision == "EXECUTE"
    assert result.events[0].executed
    assert result.events[1].decision == "RESTRICT"
    assert result.events[2].decision == "SAFE_STOP"
    assert result.events[3].decision == "SAFE_STOP"
    assert result.events[4].decision == "SAFE_STOP"
    assert result.safe_stop_count == 3
    assert result.restricted_count == 1
    assert result.frames[-1].pose.right == neutral_pose().right


def test_rest_and_hold_preserve_the_current_pose():
    sequence = SignalSequence(
        signal_id="hold-test",
        name="Hold test",
        description="",
        source_type="test",
        events=(
            SignalEvent(0.0, "CLOSE_LEFT_HAND", confidence=0.98, duration_s=0.5),
            SignalEvent(1.0, "REST", confidence=0.99, duration_s=0.5),
        ),
    )
    result = replay_signal(sequence, fps=10)
    assert result.frames[-1].pose.left.finger_curl[1] > 0.9


def test_replay_rejects_invalid_frame_rate():
    sequence = SignalSequence(
        "fps-test", "FPS test", "", "test", (SignalEvent(0, "HOLD"),)
    )
    try:
        replay_signal(sequence, fps=60)
    except ValueError as error:
        assert "fps" in str(error)
    else:
        raise AssertionError("Expected invalid fps to be rejected")
