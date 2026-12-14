from __future__ import annotations

import json
from dataclasses import dataclass, replace
from math import isfinite, isnan, log
from pathlib import Path

from .models import Command, Decision, Prediction, RobotContext, SafetyResult

FUTURE_TOLERANCE_S = 0.05  # same clock-skew allowance as the ROS adapter


@dataclass(frozen=True)
class SafetyGateConfig:
    execute_threshold: float = 0.80
    restrict_threshold: float = 0.60
    maximum_entropy: float = 0.95
    command_timeout_ms: int = 500
    minimum_obstacle_distance_m: float = 0.35
    restricted_speed_scale: float = 0.35
    normal_speed_mps: float = 0.50
    # Reversing: needs a rear clearance reading, keeps a larger margin and moves slower.
    minimum_rear_distance_m: float = 0.50
    reverse_speed_scale: float = 0.40
    # Recovery manoeuvre (off by default, so the hard stop below is unchanged unless enabled).
    # Inside the margin a robot can otherwise never move again. When enabled, the gate accepts one
    # narrow exception: a slow motion that never gets closer to the obstacle and ends farther.
    recovery_enabled: bool = False
    recovery_floor_m: float = 0.05
    recovery_max_speed_mps: float = 0.12
    recovery_max_turn_rps: float = 0.20
    recovery_min_gain_m: float = 0.02

    @classmethod
    def from_json(cls, path: str | Path) -> SafetyGateConfig:
        with Path(path).open(encoding="utf-8") as handle:
            return cls(**json.load(handle))

    def validate(self) -> None:
        if not 0 <= self.restrict_threshold <= self.execute_threshold <= 1:
            raise ValueError("Thresholds must satisfy 0 <= restrict <= execute <= 1")
        if not 0 <= self.maximum_entropy <= 1:
            raise ValueError("maximum_entropy must be between 0 and 1")
        if not 0 <= self.restricted_speed_scale <= 1:
            raise ValueError("restricted_speed_scale must be between 0 and 1")
        # NaN compares false with everything, so a NaN here used to switch a check off silently.
        if not isfinite(self.command_timeout_ms) or self.command_timeout_ms < 1:
            raise ValueError("command_timeout_ms must be finite and positive")
        if not isfinite(self.minimum_obstacle_distance_m) or self.minimum_obstacle_distance_m < 0:
            raise ValueError("minimum_obstacle_distance_m must be finite and non-negative")
        if not isfinite(self.normal_speed_mps) or self.normal_speed_mps <= 0:
            raise ValueError("normal_speed_mps must be finite and positive")
        if not isfinite(self.minimum_rear_distance_m) or self.minimum_rear_distance_m < 0:
            raise ValueError("minimum_rear_distance_m must be finite and non-negative")
        if not isfinite(self.reverse_speed_scale) or not 0 < self.reverse_speed_scale <= 1:
            raise ValueError("reverse_speed_scale must be in (0, 1]")
        for name in ("recovery_floor_m", "recovery_max_speed_mps", "recovery_max_turn_rps",
                     "recovery_min_gain_m"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.recovery_enabled and (
            self.recovery_max_speed_mps == 0 or self.recovery_min_gain_m == 0
        ):
            raise ValueError("an enabled recovery needs a positive speed limit and minimum gain")
        if self.recovery_enabled and self.recovery_floor_m >= self.minimum_obstacle_distance_m:
            raise ValueError("recovery_floor_m must be below minimum_obstacle_distance_m")


def normalized_entropy(probabilities: dict[Command, float]) -> float:
    values = [value for value in probabilities.values() if value > 0]
    if len(probabilities) <= 1:
        return 0.0
    entropy = -sum(value * log(value) for value in values)
    return entropy / log(len(probabilities))


class SafetyGate:
    """Convert uncertain AI predictions into safe robot commands.

    Safety constraints always override model confidence. A STOP command is always
    executable because it moves the system toward a safer state. Independent local
    sensors may also veto a direction that is known to be blocked.
    """

    def __init__(self, config: SafetyGateConfig | None = None) -> None:
        self.config = config or SafetyGateConfig()
        self.config.validate()

    def evaluate(self, prediction: Prediction, context: RobotContext) -> SafetyResult:
        entropy = normalized_entropy(prediction.probabilities) if prediction.valid else 1.0
        hard_stop_reasons: list[str] = []
        recovery_granted = False

        if context.emergency_stop:
            hard_stop_reasons.append("emergency_stop_active")
        if not context.communication_ok:
            hard_stop_reasons.append("communication_failure")
        if not (isfinite(context.now) and isfinite(prediction.created_at)):
            hard_stop_reasons.append("invalid_timestamp")
        else:
            age_s = context.now - prediction.created_at
            if age_s * 1000 > self.config.command_timeout_ms:
                hard_stop_reasons.append("stale_command")
            elif age_s < -FUTURE_TOLERANCE_S:
                hard_stop_reasons.append("timestamp_in_future")
        if not prediction.valid:
            hard_stop_reasons.append("invalid_probabilities")
        moving_forward = prediction.command not in (Command.STOP, Command.BACK)
        if (
            moving_forward
            and context.obstacle_distance_m is not None
            and isnan(context.obstacle_distance_m)
        ):
            # NaN compares false with every threshold, so it used to read as "no obstacle".
            hard_stop_reasons.append("invalid_obstacle_distance")
        elif (
            moving_forward
            and context.obstacle_distance_m is not None
            and context.obstacle_distance_m < self.config.minimum_obstacle_distance_m
        ):
            if self._recovery_allowed(context):
                recovery_granted = True
            else:
                hard_stop_reasons.append("obstacle_too_close")
        if prediction.command == Command.BACK:
            rear = context.rear_obstacle_distance_m
            if rear is None:
                hard_stop_reasons.append("rear_clearance_unknown")
            elif isnan(rear):
                hard_stop_reasons.append("invalid_rear_distance")
            elif rear < self.config.minimum_rear_distance_m:
                hard_stop_reasons.append("rear_obstacle_too_close")
        if (
            prediction.command != Command.STOP
            and prediction.command in context.blocked_commands
        ):
            hard_stop_reasons.append("command_conflicts_with_sensor_context")

        if hard_stop_reasons:
            return self._result(
                prediction, Decision.SAFE_STOP, Command.STOP, 0.0, entropy, hard_stop_reasons
            )

        if prediction.command == Command.STOP:
            return self._result(
                prediction, Decision.EXECUTE, Command.STOP, 0.0, entropy, ["stop_is_safe"]
            )

        if entropy > self.config.maximum_entropy:
            return self._result(
                prediction,
                Decision.SAFE_STOP,
                Command.STOP,
                0.0,
                entropy,
                ["uncertainty_too_high"],
            )

        if prediction.confidence >= self.config.execute_threshold:
            accepted = self._result(
                prediction,
                Decision.EXECUTE,
                prediction.command,
                1.0,
                entropy,
                ["confidence_accepted"],
            )
            return self._as_recovery(accepted) if recovery_granted else accepted

        if prediction.confidence >= self.config.restrict_threshold:
            accepted = self._result(
                prediction,
                Decision.RESTRICT,
                prediction.command,
                self.config.restricted_speed_scale,
                entropy,
                ["moderate_confidence"],
            )
            return self._as_recovery(accepted) if recovery_granted else accepted

        return self._result(
            prediction,
            Decision.SAFE_STOP,
            Command.STOP,
            0.0,
            entropy,
            ["confidence_too_low"],
        )

    def _as_recovery(self, accepted: SafetyResult) -> SafetyResult:
        """A recovery manoeuvre is always a restricted-speed move, never a full-speed one."""

        return replace(
            accepted,
            decision=Decision.RESTRICT,
            speed_scale=min(accepted.speed_scale, self.config.restricted_speed_scale),
            reasons=(*accepted.reasons, "recovery_manoeuvre"),
        )

    def _recovery_allowed(self, context: RobotContext) -> bool:
        """True only for a slow manoeuvre that leaves the margin without getting closer first."""

        config, recovery = self.config, context.recovery
        if not config.recovery_enabled or recovery is None:
            return False
        values = (recovery.start_distance_m, recovery.end_distance_m, recovery.speed_mps,
                  recovery.turn_rate_rps, context.obstacle_distance_m)
        if not all(value is not None and isfinite(value) for value in values):
            return False
        swept = context.obstacle_distance_m
        return (
            config.recovery_floor_m <= recovery.start_distance_m < config.minimum_obstacle_distance_m
            and swept is not None
            and swept >= recovery.start_distance_m - 1e-9  # never closer than it is now
            and recovery.end_distance_m >= recovery.start_distance_m + config.recovery_min_gain_m
            and abs(recovery.speed_mps) <= config.recovery_max_speed_mps
            and abs(recovery.turn_rate_rps) <= config.recovery_max_turn_rps
        )

    def _result(
        self,
        prediction: Prediction,
        decision: Decision,
        output: Command,
        speed_scale: float,
        entropy: float,
        reasons: list[str],
    ) -> SafetyResult:
        reverse_scale = self.config.reverse_speed_scale
        if output == Command.BACK:
            speed_scale = min(speed_scale, reverse_scale)
        return SafetyResult(
            requested_command=prediction.command,
            output_command=output,
            decision=decision,
            confidence=prediction.confidence,
            entropy=entropy,
            speed_scale=speed_scale,
            reasons=tuple(reasons),
        )
