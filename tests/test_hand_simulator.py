import pytest

from neurosafe.hand_simulator import (
    BilateralHandSimulator,
    HandAction,
)
from neurosafe.models import Command, Decision, SafetyResult


def test_left_and_right_hands_move_independently_at_whole_hand_level():
    simulator = BilateralHandSimulator(max_grasp_speed_per_s=1.0)

    left_step = simulator.step(HandAction.CLOSE_LEFT_HAND, dt_s=0.2)
    assert left_step.left_grasp_ratio == pytest.approx(0.2)
    assert left_step.right_grasp_ratio == pytest.approx(0.0)

    right_step = simulator.step(HandAction.CLOSE_RIGHT_HAND, dt_s=0.2)
    assert right_step.left_grasp_ratio == pytest.approx(0.2)
    assert right_step.right_grasp_ratio == pytest.approx(0.2)


def test_all_fingers_follow_one_coupled_grasp_synergy():
    simulator = BilateralHandSimulator()
    simulator.step(HandAction.CLOSE_LEFT_HAND, dt_s=0.2)

    curls = simulator.state.left.finger_curl
    assert curls == pytest.approx((0.3, 0.3, 0.3, 0.3, 0.3))
    assert simulator.state.left.thumb_opposition == pytest.approx(0.225)


def test_hold_and_safe_stop_preserve_the_last_safe_pose():
    simulator = BilateralHandSimulator()
    simulator.step(HandAction.CLOSE_LEFT_HAND, dt_s=0.2)
    previous = simulator.state

    hold_step = simulator.step(HandAction.HOLD, dt_s=0.2)
    assert simulator.state == previous
    assert hold_step.held

    stop_step = simulator.step(
        HandAction.CLOSE_RIGHT_HAND,
        decision=Decision.SAFE_STOP,
        speed_scale=0.0,
        dt_s=0.2,
    )
    assert simulator.state == previous
    assert stop_step.held


def test_restricted_decision_limits_motion_speed():
    simulator = BilateralHandSimulator(
        max_grasp_speed_per_s=1.0,
        restricted_speed_scale=0.25,
    )
    result = simulator.step(
        HandAction.CLOSE_LEFT_HAND,
        decision=Decision.RESTRICT,
        speed_scale=1.0,
        dt_s=0.2,
    )

    assert result.left_grasp_ratio == pytest.approx(0.05)
    assert result.speed_scale == pytest.approx(0.25)


def test_open_reset_requires_operator_and_returns_both_hands_to_open():
    simulator = BilateralHandSimulator()
    for _ in range(8):
        simulator.step(HandAction.CLOSE_LEFT_HAND)
        simulator.step(HandAction.CLOSE_RIGHT_HAND)

    with pytest.raises(ValueError, match="operator"):
        simulator.step(HandAction.RESET_OPEN)

    for _ in range(8):
        simulator.step(HandAction.RESET_OPEN, operator=True)

    assert simulator.state.left.grasp_ratio == pytest.approx(0.0)
    assert simulator.state.right.grasp_ratio == pytest.approx(0.0)


def test_safety_result_maps_only_approved_hand_commands():
    simulator = BilateralHandSimulator()
    left_result = SafetyResult(
        requested_command=Command.LEFT,
        output_command=Command.LEFT,
        decision=Decision.EXECUTE,
        confidence=0.95,
        entropy=0.2,
        speed_scale=1.0,
        reasons=("confidence_accepted",),
    )

    step = simulator.step_from_safety_result(left_result, dt_s=0.2)
    assert step.action == "CLOSE_LEFT_HAND"
    assert step.left_grasp_ratio == pytest.approx(0.3)

    stopped_result = SafetyResult(
        requested_command=Command.RIGHT,
        output_command=Command.STOP,
        decision=Decision.SAFE_STOP,
        confidence=0.55,
        entropy=0.8,
        speed_scale=0.0,
        reasons=("confidence_too_low",),
    )
    previous = simulator.state
    stop_step = simulator.step_from_safety_result(stopped_result, dt_s=0.2)

    assert simulator.state == previous
    assert stop_step.action == "HOLD"
    assert stop_step.safety_decision == "SAFE_STOP"


def test_invalid_timestep_and_speed_are_rejected():
    simulator = BilateralHandSimulator()
    with pytest.raises(ValueError, match="dt_s"):
        simulator.step(HandAction.HOLD, dt_s=0)
    with pytest.raises(ValueError, match="speed_scale"):
        simulator.step(HandAction.HOLD, speed_scale=1.2)
