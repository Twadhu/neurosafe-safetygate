"""Deterministic bilateral whole-hand kinematic simulator.

This is a software-only joint-synergy core. It does not drive physical hardware
and does not decode independent finger movement.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path

from .models import Command, Decision, SafetyResult


class HandAction(str, Enum):
    HOLD = "HOLD"
    CLOSE_LEFT_HAND = "CLOSE_LEFT_HAND"
    CLOSE_RIGHT_HAND = "CLOSE_RIGHT_HAND"
    RESET_OPEN = "RESET_OPEN"


@dataclass(frozen=True)
class HandPose:
    """One hand pose represented by a coupled whole-hand grasp ratio."""

    grasp_ratio: float = 0.0
    wrist_rotation_deg: float = 0.0

    @property
    def finger_curl(self) -> tuple[float, float, float, float, float]:
        """Return the same curl value for all five fingers."""
        return (self.grasp_ratio,) * 5

    @property
    def thumb_opposition(self) -> float:
        """Derive thumb opposition from the shared grasp synergy."""
        return min(1.0, 0.75 * self.grasp_ratio)


@dataclass(frozen=True)
class BilateralHandState:
    left: HandPose = HandPose()
    right: HandPose = HandPose()


@dataclass(frozen=True)
class HandStep:
    step: int
    action: str
    safety_decision: str
    speed_scale: float
    left_grasp_ratio: float
    right_grasp_ratio: float
    left_thumb_opposition: float
    right_thumb_opposition: float
    held: bool


class BilateralHandSimulator:
    """Move two virtual hands with bounded, coupled grasp trajectories."""

    def __init__(
        self,
        max_grasp_speed_per_s: float = 1.5,
        restricted_speed_scale: float = 0.35,
    ) -> None:
        if max_grasp_speed_per_s <= 0:
            raise ValueError("max_grasp_speed_per_s must be positive")
        if not 0 <= restricted_speed_scale <= 1:
            raise ValueError("restricted_speed_scale must be between 0 and 1")
        self.max_grasp_speed_per_s = float(max_grasp_speed_per_s)
        self.restricted_speed_scale = float(restricted_speed_scale)
        self.state = BilateralHandState()
        self.step_count = 0

    def reset(self) -> BilateralHandState:
        """Return both virtual hands to the open starting pose."""
        self.state = BilateralHandState()
        self.step_count = 0
        return self.state

    @staticmethod
    def _move_towards(current: float, target: float, maximum_delta: float) -> float:
        if current < target:
            return min(target, current + maximum_delta)
        return max(target, current - maximum_delta)

    def step(
        self,
        action: HandAction,
        decision: Decision = Decision.EXECUTE,
        speed_scale: float = 1.0,
        dt_s: float = 0.1,
        operator: bool = False,
    ) -> HandStep:
        """Advance one bounded hand-motion step.

        RESET_OPEN is a manual simulator action. It is never produced by an
        EEG rest prediction.
        """
        if dt_s <= 0:
            raise ValueError("dt_s must be positive")
        if not 0 <= speed_scale <= 1:
            raise ValueError("speed_scale must be between 0 and 1")
        if action == HandAction.RESET_OPEN and not operator:
            raise ValueError("RESET_OPEN requires an explicit operator action")

        left_target = self.state.left.grasp_ratio
        right_target = self.state.right.grasp_ratio
        if action == HandAction.CLOSE_LEFT_HAND:
            left_target = 1.0
        elif action == HandAction.CLOSE_RIGHT_HAND:
            right_target = 1.0
        elif action == HandAction.RESET_OPEN:
            left_target = 0.0
            right_target = 0.0
        elif action != HandAction.HOLD:
            raise ValueError(f"Unsupported hand action: {action}")

        if decision == Decision.SAFE_STOP:
            left_target = self.state.left.grasp_ratio
            right_target = self.state.right.grasp_ratio
            effective_scale = 0.0
        elif decision == Decision.RESTRICT:
            effective_scale = min(speed_scale, self.restricted_speed_scale)
        elif decision == Decision.EXECUTE:
            effective_scale = speed_scale
        else:
            raise ValueError(f"Unsupported safety decision: {decision}")

        maximum_delta = self.max_grasp_speed_per_s * effective_scale * dt_s
        left_ratio = self._move_towards(
            self.state.left.grasp_ratio, left_target, maximum_delta
        )
        right_ratio = self._move_towards(
            self.state.right.grasp_ratio, right_target, maximum_delta
        )
        left_ratio = min(1.0, max(0.0, left_ratio))
        right_ratio = min(1.0, max(0.0, right_ratio))

        self.state = BilateralHandState(
            left=HandPose(grasp_ratio=left_ratio),
            right=HandPose(grasp_ratio=right_ratio),
        )
        self.step_count += 1
        held = (
            action == HandAction.HOLD
            or decision == Decision.SAFE_STOP
            or effective_scale == 0.0
        )
        return HandStep(
            step=self.step_count,
            action=action.value,
            safety_decision=decision.value,
            speed_scale=effective_scale,
            left_grasp_ratio=left_ratio,
            right_grasp_ratio=right_ratio,
            left_thumb_opposition=self.state.left.thumb_opposition,
            right_thumb_opposition=self.state.right.thumb_opposition,
            held=held,
        )

    def step_from_safety_result(
        self,
        safety_result: SafetyResult,
        dt_s: float = 0.1,
    ) -> HandStep:
        """Map an approved SafetyGate output to the corresponding virtual hand."""
        if safety_result.output_command == Command.LEFT:
            action = HandAction.CLOSE_LEFT_HAND
        elif safety_result.output_command == Command.RIGHT:
            action = HandAction.CLOSE_RIGHT_HAND
        elif safety_result.output_command == Command.STOP:
            action = HandAction.HOLD
        else:
            raise ValueError(
                f"Command {safety_result.output_command.value} is not a hand action"
            )
        return self.step(
            action=action,
            decision=safety_result.decision,
            speed_scale=safety_result.speed_scale,
            dt_s=dt_s,
        )


def run_hand_demo(output_csv: str | Path | None = None) -> list[HandStep]:
    """Run a deterministic bilateral hand demo, including a manual open reset."""
    simulator = BilateralHandSimulator()
    records: list[HandStep] = []

    for _ in range(8):
        records.append(simulator.step(HandAction.CLOSE_LEFT_HAND))
    records.append(simulator.step(HandAction.HOLD))
    for _ in range(8):
        records.append(simulator.step(HandAction.CLOSE_RIGHT_HAND))
    for _ in range(8):
        records.append(
            simulator.step(HandAction.RESET_OPEN, operator=True)
        )

    if output_csv:
        path = Path(output_csv)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0])))
            writer.writeheader()
            writer.writerows(asdict(record) for record in records)
    return records
