"""Simulation physics, virtual sensors and repeatable evaluation scenarios."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, sin
from random import Random

from ..robot_simulator import CircleObstacle

Point = tuple[float, float]
DT = 0.10
RADIUS = 0.16
START = (0.0, 0.0)
DESTINATION = (4.8, 0.0)
NOMINAL = (1.0, 1.0)
CHANGED = (0.63, 0.68)
BARRIER = CircleObstacle(2.65, 0.0, 0.31)
OUTAGE_START = 4.0
OUTAGE_END = 5.0
BARRIER_TIME = 2.0
SURFACE_START = 1.2
SURFACE_END = 3.55


@dataclass(frozen=True)
class Twist:
    forward: float = 0.0
    turn: float = 0.0

    def scaled(self, scale: float) -> Twist:
        return Twist(self.forward * scale, self.turn * scale)


@dataclass(frozen=True)
class Dynamics:
    """Actuator inertia: how fast the body velocity can follow a command.

    ``None`` means no limit (the body follows commands instantly, as in phase 1).
    """

    accel: float | None = None  # forward m/s^2 when speeding up
    brake: float | None = None  # forward m/s^2 when slowing down
    turn: float | None = None  # rad/s^2, both directions

    def __post_init__(self) -> None:
        for name in ("accel", "brake", "turn"):
            value = getattr(self, name)
            if value is not None and not (isfinite(value) and value > 0):
                raise ValueError(f"{name} limit must be a positive finite number or None")

    @property
    def ideal(self) -> bool:
        return self.accel is None and self.brake is None and self.turn is None

    def slew(self, current: Twist, command: Twist) -> Twist:
        return Twist(
            self._approach(current.forward, command.forward, self.accel, self.brake),
            self._approach(current.turn, command.turn, self.turn, self.turn),
        )

    @staticmethod
    def _approach(current: float, target: float, speed_up: float | None,
                  slow_down: float | None) -> float:
        limit = speed_up if abs(target) > abs(current) else slow_down
        if limit is None:
            return target
        step = limit * DT
        return current + max(-step, min(step, target - current))

    def stopping_distance(self, speed: float) -> float:
        """Straight-line distance needed to stop from ``speed`` at the braking limit."""

        return 0.0 if self.brake is None else speed * speed / (2 * self.brake)


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    heading: float

    @property
    def point(self) -> Point:
        return self.x, self.y

    def advance(self, command: Twist, seconds: float) -> Pose:
        angle = command.turn * seconds
        half = angle / 2
        distance = command.forward * seconds * (sin(half) / half if half else 1.0)
        heading = self.heading + half
        return Pose(
            self.x + distance * cos(heading),
            self.y + distance * sin(heading),
            wrap(self.heading + angle),
        )


@dataclass(frozen=True)
class Observation:
    """Timestamped body pose and obstacle detections. Coordinates are in metres/radians."""

    timestamp: float
    pose: Pose
    obstacles: tuple[CircleObstacle, ...]
    emergency_stop: bool = False
    floor_zone: str = "base"


@dataclass(frozen=True)
class Scene:
    surface: bool = False
    obstacle: bool = False
    outage: bool = False


SCENES = {
    "delivery": Scene(),
    "surface-change": Scene(surface=True),
    "route-blocked": Scene(obstacle=True),
    "sensor-outage": Scene(outage=True),
    "combined": Scene(surface=True, obstacle=True, outage=True),
}


def wrap(angle: float) -> float:
    return atan2(sin(angle), cos(angle))


def segment_clearance(a: Point, b: Point, obstacles: Iterable[CircleObstacle]) -> float:
    """Clearance of the body footprint along a centre-line segment."""

    dx, dy = b[0] - a[0], b[1] - a[1]
    length_squared = dx * dx + dy * dy
    clearance = float("inf")
    for obstacle in obstacles:
        if length_squared:
            fraction = ((obstacle.x - a[0]) * dx + (obstacle.y - a[1]) * dy) / length_squared
            fraction = max(0.0, min(1.0, fraction))
        else:
            fraction = 0.0
        distance = hypot(obstacle.x - a[0] - fraction * dx, obstacle.y - a[1] - fraction * dy)
        clearance = min(clearance, distance - obstacle.radius - RADIUS)
    return clearance


def swept_clearance(
    pose: Pose, motion: Twist, seconds: float, obstacles: tuple[CircleObstacle, ...]
) -> float:
    clearance = float("inf")
    for _ in range(6):
        following = pose.advance(motion, seconds / 6)
        clearance = min(clearance, segment_clearance(pose.point, following.point, obstacles))
        pose = following
    return clearance


class World:
    """Truth is used for dynamics/metrics; the controller sees only observations."""

    def __init__(self, scene: Scene, seed: int) -> None:
        self.scene = scene
        self.pose = Pose(*START, 0.0)
        self.tick = 0
        self.collisions = 0
        self.random = Random(seed)
        self.surface_gains = tuple(value * self.random.uniform(0.90, 1.10) for value in CHANGED)

    @property
    def time(self) -> float:
        return round(self.tick * DT, 8)

    def advance(self, command: Twist, obstacles: tuple[CircleObstacle, ...], slip: bool) -> None:
        linear, angular = (
            self.surface_gains if slip and SURFACE_START <= self.pose.x < SURFACE_END else NOMINAL
        )
        actual = Twist(command.forward * linear, command.turn * angular)
        if swept_clearance(self.pose, actual, DT, obstacles) <= 0:
            self.collisions += 1
        else:
            self.pose = self.pose.advance(actual, DT)
        self.tick += 1

    def observe(self, obstacles: tuple[CircleObstacle, ...], emergency_stop: bool) -> Observation:
        # Synthetic absolute pose from an independent landmark/heading sensor.
        pose = Pose(
            self.pose.x + self.random.gauss(0, 0.002),
            self.pose.y + self.random.gauss(0, 0.002),
            wrap(self.pose.heading + self.random.gauss(0, 0.003)),
        )
        visible = tuple(
            obstacle
            for obstacle in obstacles
            if hypot(obstacle.x - pose.x, obstacle.y - pose.y) < 3.2
        )
        # A virtual floor marker identifies a region, independent of its physical gains.
        zone = "marked" if SURFACE_START <= pose.x < SURFACE_END else "base"
        return Observation(self.time, pose, visible, emergency_stop, zone)
