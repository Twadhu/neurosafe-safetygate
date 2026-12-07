import numpy as np
import pytest

from neurosafe.eeg_decision import decide_hierarchical_intent


def decide(motion=0.9, direction=(0.8, 0.2), **kwargs):
    return decide_hierarchical_intent(
        motion,
        direction,
        motion_threshold=0.7,
        direction_threshold=0.75,
        **kwargs,
    )


def test_decision_accepts_left_or_right_only_when_both_stages_agree():
    left = decide(direction=(0.8, 0.2))
    right = decide(direction=(0.1, 0.9))
    assert (left.action, left.reason) == ("LEFT", "intent_accepted")
    assert (right.action, right.reason) == ("RIGHT", "intent_accepted")


def test_decision_holds_when_movement_is_not_confirmed():
    result = decide(motion=0.69)
    assert result.action == "HOLD"
    assert result.reason == "movement_not_confirmed"


def test_decision_holds_when_direction_is_uncertain():
    result = decide(direction=(0.51, 0.49))
    assert result.action == "HOLD"
    assert result.reason == "direction_uncertain"


@pytest.mark.parametrize(
    "kwargs,reason",
    [
        ({"signal_quality_ok": False}, "signal_quality_rejected"),
        ({"recalibration_required": True}, "baseline_recalibration_required"),
    ],
)
def test_decision_holds_when_quality_or_baseline_is_not_ready(kwargs, reason):
    result = decide(**kwargs)
    assert result.action == "HOLD"
    assert result.reason == reason


@pytest.mark.parametrize(
    "motion,direction,motion_threshold,direction_threshold",
    [
        (float("nan"), (0.8, 0.2), 0.7, 0.75),
        (0.8, (0.8, float("inf")), 0.7, 0.75),
        (0.8, (0.8, 0.3), 0.7, 0.75),
        (0.8, (-0.1, 1.1), 0.7, 0.75),
        (0.8, (0.8, 0.2), -0.1, 0.75),
        (0.8, (0.8, 0.2), 0.7, 1.1),
    ],
)
def test_decision_rejects_invalid_probabilities_and_thresholds(
    motion, direction, motion_threshold, direction_threshold
):
    with pytest.raises(ValueError):
        decide_hierarchical_intent(
            motion,
            direction,
            motion_threshold=motion_threshold,
            direction_threshold=direction_threshold,
        )


def test_decision_accepts_threshold_above_one_as_an_abstention_mode():
    result = decide_hierarchical_intent(
        1.0,
        (1.0, 0.0),
        motion_threshold=1.01,
        direction_threshold=0.5,
    )
    assert result.action == "HOLD"
    assert result.reason == "movement_not_confirmed"
