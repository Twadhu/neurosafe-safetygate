"""Terrain for the NeuroRobotics chair: surfaces, a course, a ground sensor and a safe speed policy.

What this module is, and is not
-------------------------------
The chair meets six kinds of ground: ``asphalt``, ``mud``, ``slippery``, ``water`` (surfaces that
change how the body responds) and ``bump`` and ``pothole`` (local features). In simulation the
effect of a surface is *injected* between the controller and the robot (see ``TerrainPlant``):
Gazebo's wheel friction is not changed per zone. The numbers in ``SURFACES`` are therefore design
assumptions of the simulation, not measurements of real ground, and every result that uses them
is conditional on them.

Three pieces work together:

* ``TerrainEstimator`` guesses the surface from motion alone (commanded vs measured speed, turn
  response, jitter, braking response). It never reads the course, and it is deliberately modest:
  it returns a probability for every surface, never a hard label.
* ``GroundSensor`` is a simulated forward-looking ground profile sensor. It reports potholes as
  obstacles for the planner and the distance to a bump. Real hardware would be a depth camera or
  a downward lidar; nothing here claims that such a sensor works on real ground.
* ``TerrainPolicy`` turns the belief into a speed cap and an extra free distance. It is
  **one-sided**: the belief can only make the chair slower and more careful than the platform
  default, never faster, and uncertainty is resolved towards the most cautious plausible surface.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import cos, hypot, isfinite, sin, sqrt
from pathlib import Path
from typing import ClassVar

import numpy as np

from .embodied.world import Pose, Twist
from .robot_simulator import CircleObstacle

ASPHALT, MUD, SLIPPERY, WATER, BUMP, POTHOLE = (
    "asphalt", "mud", "slippery", "water", "bump", "pothole",
)
SURFACE_NAMES = (ASPHALT, MUD, SLIPPERY, WATER)
FEATURE_NAMES = (BUMP, POTHOLE)


@dataclass(frozen=True)
class Surface:
    """How one kind of ground changes the body, and how cautious the chair must be on it.

    ``forward_gain`` / ``turn_gain``: fraction of the commanded speed / turn rate the body
    achieves. ``jitter``: relative noise on the forward speed per control tick.
    ``brake_factor``: fraction of the normal braking deceleration the body achieves (1 = firm).
    ``speed_cap_mps``: highest command the policy allows on it (None = no cap beyond the
    platform's own). ``extra_margin_m``: additional free distance kept in front of the chair.
    ``rgba``: colour used for the Gazebo patch.
    """

    name: str
    forward_gain: float
    turn_gain: float
    jitter: float
    brake_factor: float
    speed_cap_mps: float | None
    extra_margin_m: float
    rgba: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        for name in ("forward_gain", "turn_gain", "brake_factor"):
            value = getattr(self, name)
            if not (isfinite(value) and 0.0 < value <= 1.5):
                raise ValueError(f"{name} must be in (0, 1.5]")
        if not (isfinite(self.jitter) and 0.0 <= self.jitter < 0.5):
            raise ValueError("jitter must be in [0, 0.5)")
        if self.speed_cap_mps is not None and not (
            isfinite(self.speed_cap_mps) and self.speed_cap_mps > 0
        ):
            raise ValueError("speed_cap_mps must be positive and finite or None")
        if not (isfinite(self.extra_margin_m) and self.extra_margin_m >= 0):
            raise ValueError("extra_margin_m must be non-negative and finite")


SURFACES: dict[str, Surface] = {
    ASPHALT: Surface(ASPHALT, 1.00, 1.00, 0.010, 1.00, None, 0.00, (0.24, 0.24, 0.26, 1.0)),
    MUD: Surface(MUD, 0.60, 0.65, 0.060, 0.80, 0.22, 0.05, (0.40, 0.26, 0.13, 1.0)),
    SLIPPERY: Surface(SLIPPERY, 0.90, 0.45, 0.100, 0.35, 0.18, 0.25, (0.80, 0.92, 0.98, 1.0)),
    WATER: Surface(WATER, 0.72, 0.80, 0.040, 0.60, 0.20, 0.10, (0.15, 0.40, 0.80, 0.55)),
}
BUMP_SPEED_MPS = 0.15  # highest speed over a bump (comfort and tipping), applied near it
BUMP_LOOKAHEAD_M = 0.9  # a bump this close ahead starts the slow-down


# ---------------------------------------------------------------------------------------------
# course
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Zone:
    surface: str
    x0: float
    x1: float

    def __post_init__(self) -> None:
        if self.surface not in SURFACES:
            raise ValueError(f"unknown surface {self.surface!r}; choose from {sorted(SURFACES)}")
        if not (isfinite(self.x0) and isfinite(self.x1) and self.x0 < self.x1):
            raise ValueError("a zone needs finite x0 < x1")


@dataclass(frozen=True)
class Bump:
    x: float
    width: float = 0.12
    height: float = 0.03
    y0: float = -1.2
    y1: float = 1.2

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x, self.width, self.height, self.y0, self.y1)):
            raise ValueError("bump values must be finite")
        if self.width <= 0 or self.height <= 0 or self.y0 >= self.y1:
            raise ValueError("bump needs positive width and height and y0 < y1")


@dataclass(frozen=True)
class Pothole:
    x: float
    y: float
    radius: float = 0.25

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.x, self.y, self.radius)) or self.radius <= 0:
            raise ValueError("pothole needs a finite position and a positive radius")


@dataclass(frozen=True)
class TerrainCourse:
    """Ground along the route: surface zones along x, plus bumps and potholes."""

    zones: tuple[Zone, ...]
    bumps: tuple[Bump, ...] = ()
    potholes: tuple[Pothole, ...] = ()
    default_surface: str = ASPHALT
    name: str = "course"

    def __post_init__(self) -> None:
        if self.default_surface not in SURFACES:
            raise ValueError("default_surface is not a known surface")
        ordered = sorted(self.zones, key=lambda zone: zone.x0)
        for left, right in pairwise(ordered):
            if right.x0 < left.x1 - 1e-9:
                raise ValueError(f"zones overlap between x={right.x0} and x={left.x1}")

    def surface_at(self, x: float, y: float = 0.0) -> str:
        """Surface under the chair. A pothole is not a surface: it is reported by ``feature_at``."""

        if not (isfinite(x) and isfinite(y)):
            raise ValueError("position must be finite")
        for zone in self.zones:
            if zone.x0 <= x < zone.x1:
                return zone.surface
        return self.default_surface

    def feature_at(self, x: float, y: float) -> str | None:
        """The local feature the chair centre is on, if any."""

        for bump in self.bumps:
            if abs(x - bump.x) <= bump.width / 2 and bump.y0 <= y <= bump.y1:
                return BUMP
        for hole in self.potholes:
            if hypot(x - hole.x, y - hole.y) <= hole.radius:
                return POTHOLE
        return None

    def bump_distance(self, pose: Pose, look_ahead_m: float) -> float | None:
        """Distance along the heading to the next bump, or None if none within ``look_ahead_m``."""

        best: float | None = None
        for bump in self.bumps:
            dx = bump.x - pose.x
            heading_x = cos(pose.heading)
            if abs(heading_x) < 0.2:
                continue  # driving parallel to the bump line: it is not ahead
            ahead = dx / heading_x
            lateral = pose.y + ahead * sin(pose.heading)
            # The bump still counts while the chair is on it (its far half is not yet behind).
            if -bump.width / 2 <= ahead <= look_ahead_m and bump.y0 <= lateral <= bump.y1:
                ahead = max(ahead, 0.0)
                best = ahead if best is None else min(best, ahead)
        return best

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "default_surface": self.default_surface,
            "zones": [{"surface": z.surface, "x0": z.x0, "x1": z.x1} for z in self.zones],
            "bumps": [
                {"x": b.x, "width": b.width, "height": b.height, "y0": b.y0, "y1": b.y1}
                for b in self.bumps
            ],
            "potholes": [{"x": h.x, "y": h.y, "radius": h.radius} for h in self.potholes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> TerrainCourse:
        if not isinstance(data, dict):
            raise TypeError("a terrain course is a JSON object")
        try:
            return cls(
                zones=tuple(Zone(str(z["surface"]), float(z["x0"]), float(z["x1"]))
                            for z in data.get("zones", ())),  # type: ignore[union-attr]
                bumps=tuple(Bump(**{k: float(v) for k, v in b.items()})
                            for b in data.get("bumps", ())),  # type: ignore[union-attr]
                potholes=tuple(Pothole(**{k: float(v) for k, v in h.items()})
                               for h in data.get("potholes", ())),  # type: ignore[union-attr]
                default_surface=str(data.get("default_surface", ASPHALT)),
                name=str(data.get("name", "course")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed terrain course: {exc}") from exc

    @classmethod
    def load(cls, path: str | Path) -> TerrainCourse:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def mixed_course() -> TerrainCourse:
    """The reference course used by the study, the docs and the Gazebo world."""

    return TerrainCourse(
        zones=(
            Zone(ASPHALT, -1.0, 1.0),
            Zone(MUD, 1.0, 1.8),
            Zone(SLIPPERY, 1.8, 2.4),
            Zone(WATER, 2.4, 3.1),
            Zone(ASPHALT, 3.1, 6.0),
        ),
        bumps=(Bump(3.45),),
        potholes=(Pothole(3.0, 0.0, 0.25),),
        name="mixed_course",
    )


# ---------------------------------------------------------------------------------------------
# plant: what the ground does to the commanded motion (simulation only)
# ---------------------------------------------------------------------------------------------


class TerrainPlant:
    """Apply a surface to a commanded velocity, as the body would follow it on that ground.

    Wheel grip limits how hard the body can brake (``brake_factor``), so on a slippery surface
    the body keeps rolling after the command drops. Acceleration limits are enforced upstream by
    the platform profile, so only braking is modified here.
    """

    def __init__(self, brake_mps2: float = 0.5, seed: int = 0) -> None:
        if not (isfinite(brake_mps2) and brake_mps2 > 0):
            raise ValueError("brake_mps2 must be positive and finite")
        self.brake_mps2 = brake_mps2
        self.random = np.random.default_rng(seed)
        self.actual = Twist()

    def reset(self) -> None:
        self.actual = Twist()

    def step(self, surface: str, command: Twist, dt: float, feature: str | None = None) -> Twist:
        """Body velocity for one tick. ``feature`` is the local feature under the chair, if any:
        a wheel in a pothole makes the chair labour (a quarter of the speed, half the turn)."""

        if surface not in SURFACES:
            raise ValueError(f"unknown surface {surface!r}")
        if not (isfinite(dt) and dt > 0):
            raise ValueError("dt must be positive and finite")
        if not (isfinite(command.forward) and isfinite(command.turn)):
            raise ValueError("command must be finite")
        s = SURFACES[surface]
        noise = 1.0 + s.jitter * float(self.random.standard_normal())
        target_forward = command.forward * s.forward_gain * noise
        turn = command.turn * s.turn_gain
        if feature == POTHOLE:
            target_forward *= 0.25
            turn *= 0.5
        previous = self.actual.forward
        if abs(target_forward) < abs(previous):
            step = self.brake_mps2 * s.brake_factor * dt
            forward = previous + max(-step, min(step, target_forward - previous))
        else:
            forward = target_forward
        self.actual = Twist(forward, turn)
        return self.actual


# ---------------------------------------------------------------------------------------------
# estimator: which surface am I on, from motion alone
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TerrainBelief:
    """Probability of each surface plus how many informative samples back it."""

    probabilities: dict[str, float]
    evidence: float

    @property
    def best(self) -> str:
        return max(self.probabilities, key=self.probabilities.get)

    @property
    def confidence(self) -> float:
        return self.probabilities[self.best]


def uniform_belief() -> TerrainBelief:
    p = 1.0 / len(SURFACE_NAMES)
    return TerrainBelief({name: p for name in SURFACE_NAMES}, 0.0)


class TerrainEstimator:
    """Infer the surface from commanded vs measured motion (no position, no course, no marker).

    Features, each from a short exponentially-forgetting window (about ``window_s`` seconds):

    * forward gain: measured / commanded forward speed while moving;
    * turn gain: measured / commanded turn rate while turning;
    * jitter: spread of the per-tick forward ratio;
    * braking response: measured / commanded deceleration when the command drops.

    A feature with too little excitation is left out of the comparison (a chair that never turns
    cannot say anything about its turn gain). Until ``min_evidence`` informative ticks have been
    seen the belief stays uniform, which the policy treats as "assume the worst plausible".
    """

    FORWARD_MIN = 0.08  # commanded forward speed below this carries no gain information
    TURN_MIN = 0.15
    SCALE: ClassVar[dict[str, float]] = {"forward": 0.07, "turn": 0.10, "jitter": 0.035, "brake": 0.22}

    def __init__(self, dt: float = 0.1, window_s: float = 1.2, min_evidence: float = 4.0,
                 sharpness: float = 1.0) -> None:
        if not (isfinite(dt) and dt > 0 and isfinite(window_s) and window_s > dt):
            raise ValueError("dt and window_s must be positive, with window_s > dt")
        if not (isfinite(min_evidence) and min_evidence > 0 and isfinite(sharpness)
                and sharpness > 0):
            raise ValueError("min_evidence and sharpness must be positive and finite")
        self.dt = dt
        self.decay = float(np.exp(-dt / window_s))
        self.min_evidence = min_evidence
        self.sharpness = sharpness
        self.reset()

    def reset(self) -> None:
        self._f = [0.0, 0.0]  # sum(cmd*meas), sum(cmd^2) (forward)
        self._t = [0.0, 0.0]
        self._ratios: deque[float] = deque(maxlen=round(1.2 / self.dt))
        self._brake = [0.0, 0.0]  # sum(meas decel * cmd decel), sum(cmd decel^2)
        self._n_f = 0.0
        self._n_t = 0.0
        self._n_b = 0.0
        self._previous: tuple[Twist, Twist] | None = None
        self.ticks = 0

    def update(self, command: Twist, measured: Twist) -> TerrainBelief:
        """Feed one tick: what was commanded (after the platform's slew limit) and what odometry
        measured. Returns the current belief."""

        values = (command.forward, command.turn, measured.forward, measured.turn)
        if not all(isfinite(v) for v in values):
            return self.belief()  # a corrupt sample is skipped, never learned from
        d = self.decay
        self._f = [x * d for x in self._f]
        self._t = [x * d for x in self._t]
        self._brake = [x * d for x in self._brake]
        self._n_f *= d
        self._n_t *= d
        self._n_b *= d
        if abs(command.forward) >= self.FORWARD_MIN:
            self._f[0] += command.forward * measured.forward
            self._f[1] += command.forward**2
            self._n_f += 1.0
            self._ratios.append(measured.forward / command.forward)
        if abs(command.turn) >= self.TURN_MIN:
            self._t[0] += command.turn * measured.turn
            self._t[1] += command.turn**2
            self._n_t += 1.0
        if self._previous is not None:
            prev_cmd, prev_meas = self._previous
            cmd_decel = (abs(prev_cmd.forward) - abs(command.forward)) / self.dt
            meas_decel = (abs(prev_meas.forward) - abs(measured.forward)) / self.dt
            if cmd_decel > 0.15 and abs(prev_meas.forward) > 0.05:
                self._brake[0] += cmd_decel * meas_decel
                self._brake[1] += cmd_decel**2
                self._n_b += 1.0
        self._previous = (command, measured)
        self.ticks += 1
        return self.belief()

    def features(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if self._n_f >= 2.0 and self._f[1] > 1e-9:
            out["forward"] = self._f[0] / self._f[1]
            ratios = np.asarray(self._ratios)
            if ratios.size >= 5:
                out["jitter"] = float(np.std(ratios))
        if self._n_t >= 2.0 and self._t[1] > 1e-9:
            out["turn"] = self._t[0] / self._t[1]
        if self._n_b >= 2.0 and self._brake[1] > 1e-9:
            out["brake"] = max(0.0, self._brake[0] / self._brake[1])
        return out

    def belief(self) -> TerrainBelief:
        features = self.features()
        evidence = self._n_f + self._n_t
        if evidence < self.min_evidence or "forward" not in features:
            return TerrainBelief(uniform_belief().probabilities, evidence)
        names = list(SURFACE_NAMES)
        energy = np.zeros(len(names))
        for index, name in enumerate(names):
            s = SURFACES[name]
            prototype = {"forward": s.forward_gain, "turn": s.turn_gain, "jitter": s.jitter,
                         "brake": s.brake_factor}
            for key, value in features.items():
                z = (value - prototype[key]) / self.SCALE[key]
                energy[index] += z * z
        energy = -0.5 * self.sharpness * energy
        energy -= energy.max()
        weights = np.exp(energy)
        weights /= weights.sum()
        return TerrainBelief({n: float(w) for n, w in zip(names, weights, strict=True)}, evidence)


# ---------------------------------------------------------------------------------------------
# ground sensor
# ---------------------------------------------------------------------------------------------


@dataclass
class GroundSensor:
    """Forward-looking ground profile sensor (simulated).

    It reports potholes within ``range_m`` and a ±``half_fov_rad`` cone ahead as circular
    obstacles for the planner (``inflation_m`` is the same footprint inflation the lidar uses),
    and the distance to the next bump. ``miss_rate`` is the chance a pothole is missed in one
    scan, which the study uses to show how a weak sensor degrades the result.
    """

    course: TerrainCourse
    range_m: float = 2.2
    half_fov_rad: float = 0.9
    inflation_m: float = 0.0
    miss_rate: float = 0.0
    seed: int = 0
    _random: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not (isfinite(self.range_m) and self.range_m > 0):
            raise ValueError("range_m must be positive and finite")
        if not (isfinite(self.miss_rate) and 0.0 <= self.miss_rate <= 1.0):
            raise ValueError("miss_rate must be in [0, 1]")
        if not (isfinite(self.inflation_m) and self.inflation_m >= 0):
            raise ValueError("inflation_m must be non-negative and finite")
        self._random = np.random.default_rng(self.seed)

    def potholes_ahead(self, pose: Pose) -> tuple[CircleObstacle, ...]:
        found = []
        for hole in self.course.potholes:
            dx, dy = hole.x - pose.x, hole.y - pose.y
            distance = hypot(dx, dy)
            if distance - hole.radius > self.range_m:
                continue
            bearing = np.arctan2(dy, dx) - pose.heading
            bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
            # A hole the chair is already close to stays visible whatever the cone says.
            if abs(bearing) > self.half_fov_rad and distance > hole.radius + 0.4:
                continue
            if self.miss_rate and float(self._random.random()) < self.miss_rate:
                continue
            found.append(CircleObstacle(hole.x, hole.y, hole.radius + self.inflation_m))
        return tuple(found)

    def bump_distance(self, pose: Pose) -> float | None:
        return self.course.bump_distance(pose, BUMP_LOOKAHEAD_M)


class HazardMemory:
    """Keeps hazards the ground sensor has seen, so a narrow field of view cannot flip the route.

    Without memory the chair turns, the pothole leaves the sensor cone, the straight route looks
    free again, the chair turns back, sees the pothole, and hunts left and right. Remembering a
    seen hazard can only add obstacles, so it can only make the chair more careful. A hazard is
    reported while it is within ``keep_range_m`` of the chair.
    """

    def __init__(self, keep_range_m: float = 4.0) -> None:
        if not isfinite(keep_range_m) or keep_range_m <= 0:
            raise ValueError("keep_range_m must be finite and positive")
        self.keep_range_m = keep_range_m
        self._known: dict[tuple[float, float], CircleObstacle] = {}

    def update(
        self, pose: Pose, seen: Sequence[CircleObstacle]
    ) -> tuple[CircleObstacle, ...]:
        for hazard in seen:
            self._known[(round(hazard.x, 2), round(hazard.y, 2))] = hazard
        return tuple(
            hazard for hazard in self._known.values()
            if hypot(hazard.x - pose.x, hazard.y - pose.y) - hazard.radius <= self.keep_range_m
        )

    def clear(self) -> None:
        self._known.clear()


# ---------------------------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TerrainLimits:
    """What the policy asks of the controller this tick."""

    speed_cap_mps: float | None
    extra_margin_m: float
    reason: str


class TerrainPolicy:
    """Turn a surface belief and the bump distance into a speed cap and an extra margin.

    One-sided by construction: every term can only lower the cap or raise the margin. A surface
    counts as *plausible* when its probability reaches ``plausible``; the cap is the lowest cap of
    all plausible surfaces, so a doubtful reading is resolved towards the more careful ground.
    The braking physics adds its own bound: the chair must be able to stop within the sight
    distance on the plausible surface with the poorest grip.
    """

    def __init__(self, *, brake_mps2: float = 0.5, sight_m: float | None = 1.2,
                 stop_margin_m: float = 0.10, plausible: float = 0.15,
                 bump_speed_mps: float = BUMP_SPEED_MPS) -> None:
        for name, value in (("brake_mps2", brake_mps2), ("plausible", plausible),
                            ("bump_speed_mps", bump_speed_mps)):
            if not (isfinite(value) and value > 0):
                raise ValueError(f"{name} must be positive and finite")
        if sight_m is not None and not (isfinite(sight_m) and sight_m > 0):
            raise ValueError("sight_m must be positive and finite or None")
        if not (isfinite(stop_margin_m) and stop_margin_m >= 0):
            raise ValueError("stop_margin_m must be non-negative and finite")
        self.brake_mps2 = brake_mps2
        self.sight_m = sight_m
        self.stop_margin_m = stop_margin_m
        self.plausible = plausible
        self.bump_speed_mps = bump_speed_mps

    def surface_cap(self, name: str) -> float | None:
        """Highest command allowed on ``name``: comfort cap and the stopping-distance bound."""

        s = SURFACES[name]
        caps = [] if s.speed_cap_mps is None else [s.speed_cap_mps]
        if self.sight_m is not None and s.name != ASPHALT:
            travel = max(self.sight_m - self.stop_margin_m - s.extra_margin_m, 0.10)
            caps.append(sqrt(2.0 * self.brake_mps2 * s.brake_factor * travel))
        return min(caps) if caps else None

    def limits(self, belief: TerrainBelief, bump_distance_m: float | None = None) -> TerrainLimits:
        plausible = [n for n, p in belief.probabilities.items() if p >= self.plausible]
        if not plausible:
            plausible = list(SURFACE_NAMES)
        caps = [c for c in (self.surface_cap(n) for n in plausible) if c is not None]
        margin = max(SURFACES[n].extra_margin_m for n in plausible)
        reasons = [f"surface~{'/'.join(sorted(plausible))}"]
        cap = min(caps) if caps else None
        if bump_distance_m is not None:
            cap = self.bump_speed_mps if cap is None else min(cap, self.bump_speed_mps)
            reasons.append(f"bump_in_{bump_distance_m:.2f}m")
        return TerrainLimits(cap, margin, ", ".join(reasons))


def course_hazards(course: TerrainCourse, inflation_m: float = 0.0) -> tuple[CircleObstacle, ...]:
    """All potholes of a course as planner obstacles (an oracle ground map, for tests)."""

    return tuple(CircleObstacle(h.x, h.y, h.radius + inflation_m) for h in course.potholes)


def classification_matrix(
    truth: Sequence[str], predicted: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Counts of predicted surface for each true surface."""

    matrix = {t: dict.fromkeys(SURFACE_NAMES, 0) for t in SURFACE_NAMES}
    for actual, guess in zip(truth, predicted, strict=True):
        matrix[actual][guess] += 1
    return matrix
