"""Explicit selective decision layer for hierarchical EEG motor intent."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np


MotorAction = Literal["HOLD", "LEFT", "RIGHT"]


@dataclass(frozen=True)
class MotorIntentDecision:
    action: MotorAction
    reason: str
    motion_probability: float
    direction_confidence: float


def decide_hierarchical_intent(
    motion_probability: float,
    direction_probabilities: tuple[float, float] | list[float] | np.ndarray,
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

    direction = np.asarray(direction_probabilities, dtype=float)
    if direction.shape != (2,) or not np.isfinite(direction).all():
        raise ValueError("direction_probabilities must be a finite LEFT/RIGHT vector")
    if np.any((direction < 0) | (direction > 1)):
        raise ValueError("direction probabilities must be in [0, 1]")
    if not np.isclose(direction.sum(), 1.0, atol=1e-5):
        raise ValueError("direction probabilities must sum to 1")
    if not isfinite(motion_probability) or not 0 <= motion_probability <= 1:
        raise ValueError("motion_probability must be finite and in [0, 1]")
    if not 0 <= motion_threshold <= 1.01:
        raise ValueError("motion_threshold must be in [0, 1.01]")
    if not 0 <= direction_threshold <= 1.01:
        raise ValueError("direction_threshold must be in [0, 1.01]")

    confidence = float(np.max(direction))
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
