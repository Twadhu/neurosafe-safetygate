from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from time import time


class Command(str, Enum):
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    FORWARD = "FORWARD"
    BACK = "BACK"
    STOP = "STOP"


class Decision(str, Enum):
    EXECUTE = "EXECUTE"
    RESTRICT = "RESTRICT"
    SAFE_STOP = "SAFE_STOP"


@dataclass(frozen=True)
class Prediction:
    command: Command
    probabilities: dict[Command, float]
    created_at: float = field(default_factory=time)

    @property
    def confidence(self) -> float:
        return float(self.probabilities.get(self.command, 0.0))

    @property
    def valid(self) -> bool:
        if not self.probabilities:
            return False
        values = list(self.probabilities.values())
        if any(not isfinite(value) or value < 0 or value > 1 for value in values):
            return False
        return abs(sum(values) - 1.0) <= 1e-6 and self.command in self.probabilities


@dataclass(frozen=True)
class Recovery:
    """A manoeuvre that tries to leave a safety margin the robot is already inside.

    ``start_distance_m`` is the clearance at the current pose and ``end_distance_m`` the clearance
    the manoeuvre is predicted to reach. ``speed_mps`` and ``turn_rate_rps`` are the largest
    linear and angular speeds it commands. ``context.obstacle_distance_m`` must still hold the
    smallest clearance along the whole manoeuvre, braking path included.
    """

    start_distance_m: float
    end_distance_m: float
    speed_mps: float
    turn_rate_rps: float = 0.0


@dataclass(frozen=True)
class RobotContext:
    obstacle_distance_m: float | None = None
    emergency_stop: bool = False
    communication_ok: bool = True
    now: float = field(default_factory=time)
    blocked_commands: tuple[Command, ...] = ()
    # Clearance behind the robot. ``None`` means no rear sensor: reversing is then never allowed.
    rear_obstacle_distance_m: float | None = None
    recovery: Recovery | None = None


@dataclass(frozen=True)
class SafetyResult:
    requested_command: Command
    output_command: Command
    decision: Decision
    confidence: float
    entropy: float
    speed_scale: float
    reasons: tuple[str, ...]

    @property
    def stopped(self) -> bool:
        return self.output_command == Command.STOP
