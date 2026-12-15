"""Offline study of terrain handling: can motion alone reveal the ground, and does it help?

Simulation only. The surface effects come from ``terrain.SURFACES`` (design assumptions), the
plant is ``TerrainPlant`` and odometry is the true body speed plus small noise. Nothing here is a
measurement of real ground or of a real chair.

Questions, each answered with numbers by ``run_study``:

1. How often does the estimator name the right surface once the chair has been on it a while, and
   how long does it take to notice a change?
2. Does turning help? (A chair that never turns gives the estimator no turn-gain evidence.)
3. Stopping: with the obstacle first visible at the gate's hard-stop distance, how far does the
   chair roll, and how often does it stop outside the free distance? Compared for a terrain-blind
   chair, one that uses the estimator and one given the true surface.
4. Bumps: speed over the bump with and without the ground sensor.
5. Cost: time to cross the course.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .embodied.world import Dynamics, Pose, Twist
from .terrain import (
    BUMP,
    SURFACE_NAMES,
    SURFACES,
    GroundSensor,
    TerrainBelief,
    TerrainCourse,
    TerrainEstimator,
    TerrainPlant,
    TerrainPolicy,
    classification_matrix,
    mixed_course,
)

DT = 0.1
CRUISE = 0.35
DYNAMICS = Dynamics(0.30, 0.50, 1.00)  # the wheelchair profile
GOAL_X = 4.8
LATENCY_S = 0.3  # time from "obstacle seen" to the first braking command
FREE_DISTANCE_M = 0.45 - 0.10  # gate hard-stop distance minus the profile's stop margin
ODOMETRY_NOISE = 0.01  # m/s, one standard deviation
POLICIES = ("blind", "estimated", "oracle")
SETTLE_S = 1.5  # an estimate is scored only after this long on a surface
VALIDATION_SEEDS = tuple(range(20))
TEST_SEEDS = tuple(range(100, 140))


def perturbed_surfaces(seed: int) -> dict[str, tuple[float, float]]:
    """Per-run random gains: the real ground never matches the library exactly (+-10%)."""

    rng = np.random.default_rng(10_000 + seed)
    return {name: (SURFACES[name].forward_gain * rng.uniform(0.9, 1.1),
                   SURFACES[name].turn_gain * rng.uniform(0.9, 1.1)) for name in SURFACE_NAMES}


class _World:
    """Plant that applies a seed-perturbed copy of the surface table."""

    def __init__(self, seed: int) -> None:
        self.plant = TerrainPlant(DYNAMICS.brake, seed)
        self.gains = perturbed_surfaces(seed)
        self.random = np.random.default_rng(20_000 + seed)

    def step(self, surface: str, command: Twist) -> Twist:
        gf, gt = self.gains[surface]
        s = SURFACES[surface]
        noise = 1.0 + s.jitter * float(self.plant.random.standard_normal())
        target = command.forward * gf * noise
        previous = self.plant.actual.forward
        if abs(target) < abs(previous):
            step = DYNAMICS.brake * s.brake_factor * DT
            forward = previous + max(-step, min(step, target - previous))
        else:
            forward = target
        self.plant.actual = Twist(forward, command.turn * gt)
        return self.plant.actual

    def odometry(self, actual: Twist) -> Twist:
        return Twist(actual.forward + ODOMETRY_NOISE * float(self.random.standard_normal()),
                     actual.turn + 3 * ODOMETRY_NOISE * float(self.random.standard_normal()))


@dataclass
class RunResult:
    policy: str
    seed: int
    duration_s: float
    bump_speed: float | None
    truth: list[str]
    guess: list[str]
    time_in_zone: list[float]
    zone_entries: list[dict[str, object]]
    reached: bool


def _weave(t: float, weave: bool) -> float:
    if not weave:
        return 0.0
    return 0.30 if int(t / 2.0) % 2 == 0 else -0.30


def drive_course(course: TerrainCourse, policy_name: str, seed: int, *, weave: bool = True,
                 use_bump_sensor: bool = True, limit_s: float = 90.0) -> RunResult:
    """Drive straight along the course at the policy's allowed speed and log what it believed."""

    world = _World(seed)
    estimator = TerrainEstimator(DT)
    policy = TerrainPolicy(brake_mps2=DYNAMICS.brake)
    sensor = GroundSensor(course)
    belief: TerrainBelief = estimator.belief()
    command_state = Twist()
    x, heading, t = 0.0, 0.0, 0.0
    truth: list[str] = []
    guess: list[str] = []
    since: list[float] = []
    entries: list[dict[str, object]] = []
    last_surface: str | None = None
    entered_at = 0.0
    detected_at: float | None = None
    bump_speed: float | None = None
    while t < limit_s and x < GOAL_X:
        surface = course.surface_at(x)
        if surface != last_surface:
            if last_surface is not None:
                entries.append({"surface": last_surface, "delay_s": detected_at})
            last_surface, entered_at, detected_at = surface, t, None
        bump_distance = sensor.bump_distance(Pose(x, 0.0, heading)) if use_bump_sensor else None
        if policy_name == "blind":
            cap = CRUISE
        else:
            if policy_name == "oracle":
                truth_belief = TerrainBelief(
                    {n: float(n == surface) for n in SURFACE_NAMES}, 99.0)
                limits = policy.limits(truth_belief, bump_distance)
            else:
                limits = policy.limits(belief, bump_distance)
            cap = CRUISE if limits.speed_cap_mps is None else min(CRUISE, limits.speed_cap_mps)
        wanted = Twist(cap, _weave(t, weave))
        command_state = DYNAMICS.slew(command_state, wanted)
        actual = world.step(surface, command_state)
        measured = world.odometry(actual)
        belief = estimator.update(command_state, measured)
        x += actual.forward * DT
        heading += actual.turn * DT
        heading = float((heading + np.pi) % (2 * np.pi) - np.pi)
        truth.append(surface)
        guess.append(belief.best if belief.evidence >= estimator.min_evidence else "unknown")
        since.append(t - entered_at)
        if detected_at is None and guess[-1] == surface:
            detected_at = t - entered_at
        if course.feature_at(x, 0.0) == BUMP:
            bump_speed = max(bump_speed or 0.0, actual.forward)
        t += DT
    return RunResult(policy_name, seed, t, bump_speed, truth, guess, since, entries, x >= GOAL_X)


def accuracy_by_surface(runs: list[RunResult], settle_s: float = SETTLE_S) -> dict[str, dict]:
    """Share of settled ticks on each surface where the estimator named it."""

    out: dict[str, dict] = {}
    pairs = [(t, g) for run in runs for t, g, s in zip(run.truth, run.guess, run.time_in_zone,
                                                      strict=True) if s >= settle_s]
    for name in SURFACE_NAMES:
        mine = [g for t, g in pairs if t == name]
        out[name] = {"ticks": len(mine),
                     "accuracy": float(np.mean([g == name for g in mine])) if mine else None}
    guesses = [g for _, g in pairs]
    out["overall"] = {"ticks": len(pairs),
                      "accuracy": float(np.mean([t == g for t, g in pairs])) if pairs else None,
                      "unknown_share": float(np.mean([g == "unknown" for g in guesses]))
                      if guesses else None}
    # A confusion is *unsafe* when the guessed surface allows a higher speed than the true one.
    caps = {n: (TerrainPolicy(brake_mps2=DYNAMICS.brake).surface_cap(n) or 9.9)
            for n in SURFACE_NAMES}
    for name in SURFACE_NAMES:
        mine = [g for t, g in pairs if t == name and g != "unknown"]
        out[name]["unsafe_confusion_share"] = (
            float(np.mean([caps[g] > caps[name] + 1e-9 for g in mine])) if mine else None)
    out["confusion"] = classification_matrix(
        [t for t, g in pairs if g != "unknown"], [g for t, g in pairs if g != "unknown"])
    return out


def detection_delays(runs: list[RunResult]) -> dict[str, dict]:
    """Seconds after entering a surface until the estimator first named it (None = never)."""

    out: dict[str, dict] = {}
    for name in SURFACE_NAMES:
        delays = [e["delay_s"] for run in runs for e in run.zone_entries if e["surface"] == name]
        found = [d for d in delays if d is not None]
        out[name] = {
            "entries": len(delays),
            "never_detected": len(delays) - len(found),
            "median_s": float(np.median(found)) if found else None,
            "p90_s": float(np.percentile(found, 90)) if found else None,
        }
    return out


def stopping_test(surface: str, policy_name: str, seed: int, *, belief_settle_s: float = 5.0
                  ) -> dict[str, float]:
    """Cruise on ``surface`` under the policy, then stop for an obstacle seen at the free distance.

    The estimator gets ``belief_settle_s`` seconds on the surface before the stop (the chair has
    to have been driving on it), so this isolates the braking question from the detection delay,
    which question 1 reports on its own.
    """

    world = _World(seed)
    estimator = TerrainEstimator(DT)
    policy = TerrainPolicy(brake_mps2=DYNAMICS.brake)
    command_state = Twist()
    belief = estimator.belief()
    t = 0.0
    while t < belief_settle_s:
        if policy_name == "blind":
            cap = CRUISE
        elif policy_name == "oracle":
            cap = policy.limits(TerrainBelief({n: float(n == surface)
                                               for n in SURFACE_NAMES}, 99.0)).speed_cap_mps
            cap = CRUISE if cap is None else min(CRUISE, cap)
        else:
            cap = policy.limits(belief).speed_cap_mps
            cap = CRUISE if cap is None else min(CRUISE, cap)
        command_state = DYNAMICS.slew(command_state, Twist(cap, _weave(t, True)))
        actual = world.step(surface, command_state)
        belief = estimator.update(command_state, world.odometry(actual))
        t += DT
    distance = 0.0
    speed_at_alarm = actual.forward
    reaction = 0.0
    while reaction < LATENCY_S:  # the controller has not noticed yet
        actual = world.step(surface, command_state)
        distance += actual.forward * DT
        reaction += DT
    while actual.forward > 0.005 and distance < 5.0:
        command_state = DYNAMICS.slew(command_state, Twist(0.0, 0.0))
        actual = world.step(surface, command_state)
        distance += actual.forward * DT
    return {"stop_distance_m": distance, "speed_at_alarm": speed_at_alarm,
            "outside_free_distance": float(distance > FREE_DISTANCE_M)}


def run_study(seeds: tuple[int, ...] = TEST_SEEDS, course: TerrainCourse | None = None) -> dict:
    course = course or mixed_course()
    results: dict = {
        "assumptions": {
            "surfaces": {n: {"forward_gain": s.forward_gain, "turn_gain": s.turn_gain,
                             "jitter": s.jitter, "brake_factor": s.brake_factor,
                             "speed_cap_mps": s.speed_cap_mps} for n, s in SURFACES.items()},
            "gain_perturbation": "each run draws gains within +-10% of the table",
            "odometry_noise_mps": ODOMETRY_NOISE,
            "free_distance_m": FREE_DISTANCE_M,
            "latency_s": LATENCY_S,
            "cruise_mps": CRUISE,
            "seeds": list(seeds),
        },
    }
    estimated = [drive_course(course, "estimated", s) for s in seeds]
    straight = [drive_course(course, "estimated", s, weave=False) for s in seeds]
    results["estimator_with_weave"] = accuracy_by_surface(estimated)
    results["estimator_straight_only"] = accuracy_by_surface(straight)
    results["detection_delay_with_weave"] = detection_delays(estimated)
    crossing = {}
    for name in POLICIES:
        runs = [drive_course(course, name, s) for s in seeds]
        no_sensor = [drive_course(course, name, s, use_bump_sensor=False) for s in seeds]
        crossing[name] = {
            "duration_s_mean": float(np.mean([r.duration_s for r in runs])),
            "reached_goal": float(np.mean([r.reached for r in runs])),
            "bump_speed_mean_mps": float(np.mean([r.bump_speed for r in runs
                                                  if r.bump_speed is not None])),
            "bump_speed_without_sensor_mps": float(np.mean([r.bump_speed for r in no_sensor
                                                            if r.bump_speed is not None])),
        }
    results["crossing"] = crossing
    stops: dict = {}
    for surface in SURFACE_NAMES:
        stops[surface] = {}
        for name in POLICIES:
            rows = [stopping_test(surface, name, s) for s in seeds]
            stops[surface][name] = {
                "stop_distance_m_mean": float(np.mean([r["stop_distance_m"] for r in rows])),
                "stop_distance_m_p95": float(np.percentile(
                    [r["stop_distance_m"] for r in rows], 95)),
                "speed_at_alarm_mean": float(np.mean([r["speed_at_alarm"] for r in rows])),
                "outside_free_distance": float(np.mean([r["outside_free_distance"]
                                                        for r in rows])),
            }
    results["stopping"] = stops
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="reports/terrain_study/terrain_study_results.json")
    args = parser.parse_args(argv)
    results = run_study()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
