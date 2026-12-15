"""Assistive-wheelchair platform profile.

NeuroRobotics is the research project; an assistive wheelchair is one application of it, for
people who cannot use a hand or joystick (for example after a severe spinal injury) and steer by
motor imagery. This module only describes the *platform*: how fast it may go, how gently it may
speed up and brake, and how much free distance it keeps. It never touches the EEG decoder or the
SafetyGate confidence thresholds, and a profile can only make a gate configuration stricter.

The numbers are conservative design inputs for the simulation, not datasheet values or a
certified limit. Replace them with the figures of the real chair before any claim about it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite

from .embodied.controller import CRUISE_MPS, MAX_TURN_RPS
from .embodied.world import Dynamics
from .safety_gate import SafetyGateConfig

COMMAND_CAP_FACTOR = 1.10
BRAKING_GAIN_FLOOR = 1.30  # brake as if the floor could be 30% faster than the model believes


@dataclass(frozen=True)
class WheelchairProfile:
    name: str = "wheelchair"
    cruise_mps: float = 0.35  # fastest forward speed the planner may ask for
    max_turn_rps: float = 0.50  # fastest turn rate: gentle, the occupant has little trunk control
    accel_mps2: float = 0.30  # speeding up
    brake_mps2: float = 0.50  # slowing down, also when stopping for an obstacle
    turn_accel_rps2: float = 1.00
    stop_margin_m: float = 0.10  # free distance kept after the chair has stopped
    min_obstacle_distance_m: float = 0.45  # gate hard stop, lidar range from the sensor
    restricted_speed_scale: float = 0.35
    reverse_mps: float = 0.14  # backing up is slower still: the occupant cannot see behind

    def __post_init__(self) -> None:
        for field in ("cruise_mps", "max_turn_rps", "accel_mps2", "brake_mps2",
                      "turn_accel_rps2", "min_obstacle_distance_m"):
            value = getattr(self, field)
            if not (isfinite(value) and value > 0):
                raise ValueError(f"{field} must be positive and finite")
        if not (isfinite(self.reverse_mps) and 0 < self.reverse_mps <= self.cruise_mps):
            raise ValueError("reverse_mps must be positive and no faster than cruise_mps")
        if not (isfinite(self.stop_margin_m) and self.stop_margin_m >= 0):
            raise ValueError("stop_margin_m must be non-negative and finite")
        if not (isfinite(self.restricted_speed_scale) and 0 <= self.restricted_speed_scale <= 1):
            raise ValueError("restricted_speed_scale must be between 0 and 1")
        if self.cruise_mps > CRUISE_MPS or self.max_turn_rps > MAX_TURN_RPS:
            raise ValueError("a profile may only lower the planner speed limits")
        if self.stopping_distance_m() + self.stop_margin_m >= self.min_obstacle_distance_m:
            raise ValueError("the gate hard-stop distance must exceed braking distance plus margin")

    @property
    def dynamics(self) -> Dynamics:
        """Actuator inertia the controller plans with and the ROS node enforces."""

        return Dynamics(self.accel_mps2, self.brake_mps2, self.turn_accel_rps2)

    def stopping_distance_m(self, speed_mps: float | None = None) -> float:
        speed = self.cruise_mps if speed_mps is None else speed_mps
        return self.dynamics.stopping_distance(speed)

    def apply_to(self, config: SafetyGateConfig) -> SafetyGateConfig:
        """Return ``config`` made at least as strict as the profile; thresholds stay untouched."""

        return replace(
            config,
            normal_speed_mps=min(config.normal_speed_mps, self.cruise_mps),
            minimum_obstacle_distance_m=max(
                config.minimum_obstacle_distance_m, self.min_obstacle_distance_m
            ),
            restricted_speed_scale=min(
                config.restricted_speed_scale, self.restricted_speed_scale
            ),
        )

    @property
    def command_cap_mps(self) -> float:
        """Largest forward command: +10% over cruise, so a slow floor cannot make it over-drive."""

        return COMMAND_CAP_FACTOR * self.cruise_mps

    def controller_options(self) -> dict[str, object]:
        """Keyword arguments for ``MotorController``."""

        return {
            "dynamics": self.dynamics,
            "stop_margin_m": self.stop_margin_m,
            "cruise_mps": self.cruise_mps,
            "reverse_mps": self.reverse_mps,
            "max_turn_rps": self.max_turn_rps,
            "command_cap_mps": self.command_cap_mps,
            "braking_gain_floor": BRAKING_GAIN_FLOOR,
        }


PROFILES: dict[str, WheelchairProfile] = {"wheelchair": WheelchairProfile()}


def get_profile(name: str | None) -> WheelchairProfile | None:
    """Look a profile up by name; an empty name or ``none`` means the unchanged robot."""

    key = (name or "").strip().lower()
    if key in ("", "none"):
        return None
    if key not in PROFILES:
        raise ValueError(f"unknown platform profile {name!r}; choose from {sorted(PROFILES)}")
    return PROFILES[key]
