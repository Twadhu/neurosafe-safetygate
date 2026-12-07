"""Explicit selective decision layer for hierarchical EEG motor intent."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from typing import Literal


MotorAction = Literal["HOLD", "LEFT", "RIGHT"]


@dataclass(frozen=True)
class MotorIntentDecision:
    action: MotorAction
    reason: str
    motion_probability: float
    direction_confidence: float


def decide_hierarchical_intent(
    motion_probability: float,
    direction_probabilities: Sequence[float],
    *,
    motion_threshold: float,
    direction_threshold: float,
    signal_quality_ok: bool = True,
    recalibration_required: bool = False,
) -> MotorIntentDecision:
    """Accept movement only when both stages and signal-quality checks agree.

    This is an EEG intent-abstention policy. The independent robot SafetyGate must still
    validate sensor freshness, obstacles, communications, emergency stop and actuator limits.
    """

    try:
        direction = tuple(float(value) for value in direction_probabilities)
    except (TypeError, ValueError) as exc:
        raise ValueError("direction_probabilities must be a finite LEFT/RIGHT vector") from exc
    if len(direction) != 2 or not all(isfinite(value) for value in direction):
        raise ValueError("direction_probabilities must be a finite LEFT/RIGHT vector")
    if any(not 0 <= value <= 1 for value in direction):
        raise ValueError("direction probabilities must be in [0, 1]")
    if not isclose(sum(direction), 1.0, abs_tol=1e-5):
        raise ValueError("direction probabilities must sum to 1")
    if not isfinite(motion_probability) or not 0 <= motion_probability <= 1:
        raise ValueError("motion_probability must be finite and in [0, 1]")
    if not 0 <= motion_threshold <= 1.01:
        raise ValueError("motion_threshold must be in [0, 1.01]")
    if not 0 <= direction_threshold <= 1.01:
        raise ValueError("direction_threshold must be in [0, 1.01]")

    confidence = max(direction)
    if not signal_quality_ok:
        return MotorIntentDecision(
            "HOLD", "signal_quality_rejected", motion_probability, confidence
        )
    if recalibration_required:
        return MotorIntentDecision(
            "HOLD", "baseline_recalibration_required", motion_probability, confidence
        )
    if motion_probability < motion_threshold:
        return MotorIntentDecision(
            "HOLD", "movement_not_confirmed", motion_probability, confidence
        )
    if confidence < direction_threshold:
        return MotorIntentDecision("HOLD", "direction_uncertain", motion_probability, confidence)

    action: MotorAction = "LEFT" if direction[0] >= direction[1] else "RIGHT"
    return MotorIntentDecision(action, "intent_accepted", motion_probability, confidence)
