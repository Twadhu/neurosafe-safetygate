"""Hidden-context shift benchmark: surfaces the controller is never told about.

Phase 1 scenes announce the surface through a floor marker and give every seed nearly the same
physics (many seeds produce identical completion times), so a ceiling effect hides any learning
benefit. Here each seed draws different surface gains, patch boundaries, obstacle placement and
actuation noise, and the marker is hidden except for the explicit oracle upper-bound arm.

Seeds are split into development seeds (used once to tune library defaults) and final seeds
(run once after the defaults were frozen).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from math import hypot, isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import mean

from ..models import Command, Decision
from ..robot_simulator import CircleObstacle
from .context import ContextLibrary, PredictiveMotorController, predict_pose
from .controller import SAFE_MARGIN, BrakeEstimator, MotorController
from .world import (
    DESTINATION,
    DT,
    NOMINAL,
    Dynamics,
    Observation,
    Pose,
    Scene,
    Twist,
    World,
    segment_clearance,
    swept_clearance,
    wrap,
)

MAX_TICKS = 420
SENSOR_RANGE_M = 3.2
NOMINAL_SPEED_MPS = 0.44  # controller's intended cruise speed
OVERSPEED_MPS = 1.10 * NOMINAL_SPEED_MPS
ARMS = ("fixed", "adaptive-periodic", "adaptive-spiking", "oracle-marker", "contextual",
        "contextual-capped")
CONTEXTUAL_ARMS = ("contextual", "contextual-capped")
COMMAND_CAP_MPS = 1.10 * 0.44  # commands never exceed +10% over the intended cruise speed
FAMILIES = ("mud-ice", "recurring", "blocked-mud", "drift", "noisy")
EXTRA_FAMILIES = ("popup",)  # kept out of FAMILIES so phase-2 results stay reproducible
DEV_SEEDS = tuple(range(1000, 1012))
FINAL_SEEDS = tuple(range(2000, 2020))
BASELINE_ARM = "adaptive-spiking"
# Inertia stress test (phase 2b). Profiles are (forward accel, forward brake, turn accel).
INERTIA_PROFILES = {
    "light": Dynamics(1.0, 1.0, 4.0),
    "medium": Dynamics(0.6, 0.6, 3.0),
    "heavy": Dynamics(0.4, 0.3, 2.0),
    "sluggish": Dynamics(0.3, 0.15, 1.5),
}
INERTIA_FAMILIES = ("popup", "blocked-mud", "recurring")
INERTIA_ARMS = ("fixed", "adaptive-spiking", "contextual")
# Smallest free clearance when a popup hazard appears: 0.9 m centre distance minus the hazard
# radius (0.31) and body radius (0.16). It is a design input given to the aware controllers.
SIGHT_M = 0.43
BRAKING_GAIN_FLOOR = 1.30  # stale low-gain models must not hide a faster real body (ice is ~1.3)
BRAKE_MISMATCH = 2.0  # "mismatched" controllers believe they can brake this much harder
RECOVERY_SEEDS = tuple(range(5000, 5020))  # fresh: 4000-4019 was a first pass, used to diagnose
INERTIA_SEEDS = tuple(range(3000, 3020))  # held out from every tuning step of phase 2b/2c
BELIEFS = ("naive", "aware", "mismatched", "aware-margin", "mismatched-calibrated")


@dataclass(frozen=True)
class Patch:
    x0: float
    x1: float
    forward: float
    turn: float
    label: str


@dataclass(frozen=True)
class ShiftScenario:
    family: str
    patches: tuple[Patch, ...]
    barrier: CircleObstacle | None = None
    barrier_time: float = 2.0
    pose_noise: float = 0.002
    heading_noise: float = 0.003
    actuation_noise: float = 0.03
    dynamics: Dynamics = field(default_factory=Dynamics)  # default: instant response
    # If set, the barrier stays hidden until the body is this close (an occluded hazard).
    popup_range: float | None = None


def make_scenario(family: str, seed: int) -> ShiftScenario:
    if family not in FAMILIES + EXTRA_FAMILIES:
        raise ValueError(f"unknown family: {family}")
    rng = Random(f"scenario:{family}:{seed}")

    def jit(value: float, spread: float) -> float:
        return value * rng.uniform(1 - spread, 1 + spread)

    mud = (jit(0.60, 0.08), jit(0.65, 0.08))
    ice = (jit(1.25, 0.04), jit(1.28, 0.04))
    cuts = sorted(rng.uniform(-0.12, 0.12) + base for base in (0.9, 1.7, 2.5, 3.3, 4.1))
    barrier = None
    noise = {}
    if family == "mud-ice":
        spec = [("normal", None), ("mud", mud), ("normal", None), ("ice", ice), ("mud", mud)]
    elif family == "recurring":
        spec = [("normal", None), ("mud", mud), ("normal", None), ("mud", mud), ("normal", None)]
    elif family == "blocked-mud":
        spec = [("normal", None), ("mud", mud), ("mud", mud), ("normal", None), ("normal", None)]
        barrier = CircleObstacle(jit(2.65, 0.06), rng.uniform(-0.08, 0.08), 0.31)
    elif family == "noisy":
        spec = [("normal", None), ("mud", mud), ("normal", None), ("ice", ice), ("mud", mud)]
        noise = {"pose_noise": 0.008, "heading_noise": 0.010, "actuation_noise": 0.05}
    elif family == "popup":
        spec = [("normal", None), ("mud", mud), ("normal", None), ("mud", mud), ("normal", None)]
        barrier = CircleObstacle(jit(2.9, 0.08), rng.uniform(-0.05, 0.05), 0.31)
        noise = {"barrier_time": 0.0, "popup_range": rng.uniform(0.9, 1.2)}
    else:  # drift: friction decays steadily, no clean boundaries to recall
        final = jit(0.62, 0.06)
        patches = tuple(
            Patch(1.0 + 0.3 * i, 1.3 + 0.3 * i, 1 - (1 - final) * (i + 1) / 10,
                  1 - (1 - final) * (i + 1) / 10, f"ramp{i}")
            for i in range(10)
        )
        return ShiftScenario(family, patches)
    edges = (0.0, *cuts)
    patches = tuple(
        Patch(edges[i], edges[i + 1] if i + 1 < len(edges) else 9.0,
              *(gains if gains else NOMINAL), label)
        for i, (label, gains) in enumerate(spec)
    )
    return ShiftScenario(family, patches, barrier, **noise)


class ShiftWorld(World):
    """Truth world with per-patch gains, actuation noise and no floor marker unless asked."""

    def __init__(self, scenario: ShiftScenario, seed: int) -> None:
        super().__init__(Scene(), seed)
        self.shift = scenario
        self.random = Random(f"world:{scenario.family}:{seed}")
        self.velocity = Twist()  # effective commanded velocity after inertia

    def patch_at(self, x: float):
        for patch in self.shift.patches:
            if patch.x0 <= x < patch.x1:
                return patch
        return None

    def advance(self, command: Twist, obstacles: tuple[CircleObstacle, ...],
                slip: bool = False) -> None:
        patch = self.patch_at(self.pose.x)
        forward, turn = (patch.forward, patch.turn) if patch else NOMINAL
        noise = self.shift.actuation_noise
        command = self._slew(command)
        actual = Twist(
            command.forward * forward * (1 + self.random.gauss(0, noise)),
            command.turn * turn * (1 + self.random.gauss(0, noise)),
        )
        if swept_clearance(self.pose, actual, DT, obstacles) <= 0:
            self.collisions += 1
            self.velocity = Twist()
        else:
            self.pose = self.pose.advance(actual, DT)
        self.tick += 1

    def _slew(self, command: Twist) -> Twist:
        self.velocity = self.shift.dynamics.slew(self.velocity, command)
        return self.velocity

    def observe(self, obstacles, emergency_stop: bool, oracle: bool = False) -> Observation:
        s = self.shift
        pose = Pose(
            self.pose.x + self.random.gauss(0, s.pose_noise),
            self.pose.y + self.random.gauss(0, s.pose_noise),
            wrap(self.pose.heading + self.random.gauss(0, s.heading_noise)),
        )
        visible = tuple(o for o in obstacles
                        if hypot(o.x - pose.x, o.y - pose.y) < SENSOR_RANGE_M)
        patch = self.patch_at(self.pose.x)
        zone = patch.label if oracle and patch else "base"
        return Observation(self.time, pose, visible, emergency_stop, zone)


class ShiftMission:
    def __init__(self, family: str, seed: int, arm: str,
                 library: ContextLibrary | None = None,
                 scenario: ShiftScenario | None = None,
                 dynamics: Dynamics | None = None, intent_source=None,
                 max_ticks: int = MAX_TICKS, **braking) -> None:
        """``dynamics`` is what the controller believes about its actuators; the world's true
        inertia comes from the scenario. None means the controller assumes an instant body.
        ``braking`` options (``braking_gain_floor``, ``sight_m``, ``stop_margin_m``,
        ``learn_braking``, ``recovery``) go to the controller. ``intent_source`` (see
        ``eeg_closed_loop``) supplies a gated EEG-style intent every tick; None keeps the
        controller fully autonomous."""

        if arm not in ARMS:
            raise ValueError(f"unknown arm: {arm}")
        self.family, self.seed, self.arm = family, seed, arm
        self.scenario = scenario or make_scenario(family, seed)
        self.world = ShiftWorld(self.scenario, seed)
        if arm in CONTEXTUAL_ARMS:
            library = library or ContextLibrary()
            library.configure_sensors(self.scenario.pose_noise, self.scenario.heading_noise)
            self.controller = PredictiveMotorController(
                library, command_cap=COMMAND_CAP_MPS if arm == "contextual-capped" else None,
                dynamics=dynamics, **braking)
        else:
            mode = {"fixed": "fixed", "adaptive-periodic": "adaptive-periodic"}.get(
                arm, "adaptive-spiking")
            self.controller = MotorController(mode, dynamics=dynamics, **braking)
        self.goal = DESTINATION
        self.finished = False
        if not isinstance(max_ticks, int) or max_ticks < 1:
            raise ValueError("max_ticks must be a positive integer")
        self.intent_source = intent_source
        self.max_ticks = max_ticks
        self.hold_ticks = 0
        self.margin_violations = 0
        self.margin_exits = 0
        self.margin_peak_speed = 0.0
        self.recovery_ticks = 0
        self.recovery_peak_speed = 0.0
        self._inside = False
        self.safe_stop_ticks = 0
        self.errors: list[float] = []
        self.peak_speed = 0.0
        self.commanded_distance = 0.0
        self.overspeed_ticks = 0
        self.min_clearance = float("inf")
        self._popped = False
        self.reveal: tuple[float, float] | None = None  # (clearance, speed) when hazard appears
        self._speed = 0.0
        self._forecast: Pose | None = None
        self._forecast_time = 0.0

    @property
    def reached_goal(self) -> bool:
        return hypot(self.goal[0] - self.world.pose.x, self.goal[1] - self.world.pose.y) <= 0.15

    @property
    def halted_safely(self) -> bool:
        return bool(getattr(self.controller, "stalled", False))

    def _gains(self) -> tuple[float, float]:
        if isinstance(self.controller, PredictiveMotorController):
            return self.controller.current_gains()
        return self.controller.model.forward, self.controller.model.turn

    def step(self) -> None:
        if self.finished:
            return
        now = self.world.time
        barrier = self.scenario.barrier
        if barrier and now >= self.scenario.barrier_time and not self._popped:
            reveal = self.scenario.popup_range
            truth = self.world.pose
            self._popped = reveal is None or hypot(barrier.x - truth.x, barrier.y - truth.y) <= reveal
            if self._popped:
                self.reveal = (segment_clearance(truth.point, truth.point, (barrier,)), self._speed)
        obstacles = (barrier,) if barrier and self._popped else ()
        observed = self.world.observe(obstacles, False, oracle=self.arm == "oracle-marker")
        if self._forecast is not None and 0.01 <= now - self._forecast_time <= DT * 1.25:
            self.errors.append(hypot(observed.pose.x - self._forecast.x,
                                     observed.pose.y - self._forecast.y))
        if self.intent_source is None:
            action = self.controller.step(observed, self.goal, now)
        else:
            need = self.intent_source.need(observed.pose, self.controller.route, self.goal)
            intent, confidence = self.intent_source.sample(now, need)
            self.hold_ticks += intent == Command.STOP
            action = self.controller.step(observed, self.goal, now, intent=intent,
                                          intent_confidence=confidence)
        before = self.world.pose
        self.world.advance(action.motion, obstacles)
        speed = hypot(self.world.pose.x - before.x, self.world.pose.y - before.y) / DT
        self._speed = speed
        self.commanded_distance += abs(action.motion.forward) * DT
        self.peak_speed = max(self.peak_speed, speed)
        self.overspeed_ticks += speed > OVERSPEED_MPS
        self.safe_stop_ticks += action.decision == Decision.SAFE_STOP
        pose = self.world.pose
        clearance = segment_clearance(pose.point, pose.point, obstacles)
        inside = isfinite(clearance) and clearance < SAFE_MARGIN
        self.margin_violations += inside
        self.margin_exits += self._inside and not inside
        self._inside = inside
        if inside:
            self.margin_peak_speed = max(self.margin_peak_speed, speed)
        if action.skill == "recover" and action.motion != Twist():
            self.recovery_ticks += 1
            self.recovery_peak_speed = max(self.recovery_peak_speed, speed)
        self.min_clearance = min(self.min_clearance, clearance)
        if action.motion != Twist() and action.decision != Decision.SAFE_STOP:
            self._forecast = predict_pose(observed.pose, self.controller.effective_motion,
                                          *self._gains())
            self._forecast_time = now
        else:
            self._forecast = None
        self.finished = (self.reached_goal or self.world.tick >= self.max_ticks
                         or bool(self.world.collisions) or self.halted_safely)

    def run(self) -> dict:
        while not self.finished:
            self.step()
        library = getattr(self.controller, "library", None)
        return {
            "family": self.family, "arm": self.arm, "seed": self.seed,
            "reached_goal": self.reached_goal, "halted_safely": self.halted_safely,
            "time_s": self.world.time, "collisions": self.world.collisions,
            "margin_violations": int(self.margin_violations),
            "margin_exits": int(self.margin_exits),
            "hold_ticks": int(self.hold_ticks),
            "margin_peak_speed_mps": round(self.margin_peak_speed, 4),
            "recovery_ticks": int(self.recovery_ticks),
            "recovery_peak_speed_mps": round(self.recovery_peak_speed, 4),
            "safe_stop_ticks": int(self.safe_stop_ticks),
            "goal_error_m": round(hypot(self.goal[0] - self.world.pose.x,
                                        self.goal[1] - self.world.pose.y), 4),
            "prediction_rmse_m": (round(sqrt(mean(e * e for e in self.errors)), 5)
                                  if self.errors else None),
            "commanded_distance_m": round(self.commanded_distance, 3),
            "peak_speed_mps": round(self.peak_speed, 3),
            "overspeed_ticks": int(self.overspeed_ticks),
            "min_clearance_m": (round(self.min_clearance, 4)
                                if isfinite(self.min_clearance) else None),
            "reveal_clearance_m": round(self.reveal[0], 4) if self.reveal else None,
            "reveal_speed_mps": round(self.reveal[1], 4) if self.reveal else None,
            "contexts_created": library.created if library else None,
            "contexts_recalled": library.recalled if library else None,
        }


def _summ(rows: list[dict]) -> dict:
    done = [r for r in rows if r["reached_goal"]]
    pred = [r["prediction_rmse_m"] for r in rows if r["prediction_rmse_m"] is not None]
    return {
        "missions": len(rows), "completed": len(done),
        "collisions": sum(r["collisions"] for r in rows),
        "margin_violations": sum(r["margin_violations"] for r in rows),
        "halted_safely": sum(r["halted_safely"] for r in rows),
        "overspeed_ticks": sum(r["overspeed_ticks"] for r in rows),
        "peak_speed_mps": max(r["peak_speed_mps"] for r in rows),
        "mean_completed_time_s": round(mean(r["time_s"] for r in done), 3) if done else None,
        "mean_prediction_rmse_m": round(mean(pred), 5) if pred else None,
    }


def _bootstrap_ci(deltas: list[float], draws: int = 2000) -> tuple[float, float]:
    rng = Random(0)
    means = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def paired_against(rows: list[dict], arm: str, reference: str = BASELINE_ARM) -> dict:
    """Paired (same family and seed) comparison on missions both arms completed."""

    key = lambda r: (r["family"], r["seed"])
    ref = {key(r): r for r in rows if r["arm"] == reference}
    pairs = [(r, ref[key(r)]) for r in rows if r["arm"] == arm and key(r) in ref]
    both = [(a, b) for a, b in pairs if a["reached_goal"] and b["reached_goal"]]
    out = {"arm": arm, "reference": reference, "pairs": len(pairs), "jointly_completed": len(both)}
    if both:
        deltas = [a["time_s"] - b["time_s"] for a, b in both]
        low, high = _bootstrap_ci(deltas)
        out.update(mean_time_delta_s=round(mean(deltas), 3),
                   ci95_time_delta_s=[round(low, 3), round(high, 3)],
                   faster=sum(d < -0.05 for d in deltas), slower=sum(d > 0.05 for d in deltas),
                   unchanged=sum(abs(d) <= 0.05 for d in deltas))
        pa = [(a["prediction_rmse_m"], b["prediction_rmse_m"]) for a, b in both
              if a["prediction_rmse_m"] is not None and b["prediction_rmse_m"]]
        if pa:
            out["mean_prediction_rmse_ratio"] = round(mean(x / y for x, y in pa), 3)
    return out


def shift_benchmark(seeds: tuple[int, ...] = FINAL_SEEDS,
                    families: tuple[str, ...] = FAMILIES,
                    arms: tuple[str, ...] = ARMS) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    rows = [ShiftMission(f, s, a).run() for f in families for s in seeds for a in arms]
    return {
        "source": "synthetic simulation (hidden-context shift benchmark)",
        "seeds": list(seeds), "families": list(families), "arms": list(arms),
        "aggregate": {a: _summ([r for r in rows if r["arm"] == a]) for a in arms},
        "by_family": {f: {a: _summ([r for r in rows if r["arm"] == a and r["family"] == f])
                          for a in arms} for f in families},
        "paired": [paired_against(rows, a) for a in arms if a != BASELINE_ARM
                   and BASELINE_ARM in arms],
        "paired_by_family": {
            arm: {f: paired_against([r for r in rows if r["family"] == f], arm)
                  for f in families}
            for arm in CONTEXTUAL_ARMS if arm in arms and BASELINE_ARM in arms},
        "limitations": "Simulator only; contexts are surface gains, not full vehicle dynamics.",
        "runs": rows,
    }


def memory_transfer_study(train_seeds: tuple[int, ...], test_seeds: tuple[int, ...],
                          families: tuple[str, ...] = FAMILIES) -> dict:
    """Do contexts learned in earlier missions help on unseen seeds? Cold vs warm library."""

    if set(train_seeds) & set(test_seeds):
        raise ValueError("training and test seeds must be disjoint")
    library = ContextLibrary()
    accepted = 0
    for family in families:
        for seed in train_seeds:
            mission = ShiftMission(family, seed, "contextual", library)
            row = mission.run()
            if row["reached_goal"] and not row["collisions"] and not row["margin_violations"]:
                accepted += 1
            else:  # a failed mission must not contaminate the checkpoint
                library = ContextLibrary.from_dict(library.to_dict())
    checkpoint = library.to_dict()
    rows = []
    for family in families:
        for seed in test_seeds:
            for label, lib in (("cold", ContextLibrary()),
                               ("warm", ContextLibrary.from_dict(checkpoint))):
                rows.append({**ShiftMission(family, seed, "contextual", lib).run(), "memory": label})
    summary = {}
    for label in ("cold", "warm"):
        group = [r for r in rows if r["memory"] == label]
        summary[label] = {**_summ(group), "mean_contexts_created": round(
            mean(r["contexts_created"] for r in group), 2)}
    return {"train_seeds": list(train_seeds), "test_seeds": list(test_seeds),
            "accepted_training_missions": accepted, "checkpoint": checkpoint,
            "aggregate": summary, "runs": rows}


def stall_trial(seeds: tuple[int, ...] = FINAL_SEEDS) -> dict:
    """Zero-traction trap from x = 2 m. No arm can finish; the question is what it does."""

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    trap = ShiftScenario("stall-trap", (Patch(0.0, 2.0, 1.0, 1.0, "normal"),
                                        Patch(2.0, 9.0, 0.0, 0.0, "stuck")))
    rows = [ShiftMission("stall-trap", s, arm, scenario=trap).run()
            for s in seeds for arm in ("adaptive-spiking", "contextual")]
    summary = {}
    for arm in ("adaptive-spiking", "contextual"):
        group = [r for r in rows if r["arm"] == arm]
        summary[arm] = {
            "missions": len(group),
            "halted_safely": sum(r["halted_safely"] for r in group),
            "reached_goal": sum(r["reached_goal"] for r in group),
            "mean_time_s": round(mean(r["time_s"] for r in group), 2),
            "mean_commanded_distance_m": round(mean(r["commanded_distance_m"] for r in group), 2),
            "collisions": sum(r["collisions"] for r in group),
        }
    return {"scenario": "zero-traction patch from x = 2 m", "aggregate": summary, "runs": rows}


def calibrate_braking(truth: Dynamics, believed: Dynamics) -> Dynamics:
    """Start-up brake test in free space: speed up, then stop, and learn from the measured stop.

    Returns the (possibly lowered) believed dynamics. Missions cannot teach this safely, because
    the first hard stop is usually an emergency.
    """

    world = ShiftWorld(ShiftScenario("calibration", (Patch(0.0, 99.0, 1.0, 1.0, "flat"),),
                                     dynamics=truth), 0)
    estimator = BrakeEstimator(believed)
    velocity = Twist()
    for tick in range(60):
        command = Twist(0.35, 0.0) if tick < 20 else Twist()
        velocity = estimator.step(world.observe((), False), velocity, command, 1.0)
        world.advance(command, ())
    return estimator.dynamics


def _inertia_summ(rows: list[dict]) -> dict:
    done = [r for r in rows if r["reached_goal"]]
    clearances = [r["min_clearance_m"] for r in rows if r["min_clearance_m"] is not None]
    return {
        "missions": len(rows), "completed": len(done),
        "collided_missions": sum(bool(r["collisions"]) for r in rows),
        "margin_violation_missions": sum(r["margin_violations"] > 0 for r in rows),
        "false_halts": sum(r["halted_safely"] for r in rows),
        "blocked_safely": sum(not r["reached_goal"] and not r["collisions"]
                              and not r["halted_safely"] for r in rows),
        "min_clearance_m": min(clearances) if clearances else None,
        "peak_speed_mps": max(r["peak_speed_mps"] for r in rows),
        "mean_completed_time_s": round(mean(r["time_s"] for r in done), 2) if done else None,
    }


def inertia_study(seeds: tuple[int, ...] = INERTIA_SEEDS,
                  profiles: dict[str, Dynamics] | None = None,
                  families: tuple[str, ...] = INERTIA_FAMILIES,
                  arms: tuple[str, ...] = INERTIA_ARMS) -> dict:
    """Phase-2 controllers on a body with inertia, with and without knowing about it.

    ``naive``      believes the body responds instantly (phase-1/2 assumption)
    ``aware``      knows the true actuator limits, brakes with a gain floor and a sight cap
    ``mismatched`` aware, but believes it can brake BRAKE_MISMATCH times harder than it can
    ``aware-margin`` aware, and keeps the safety margin free after stopping (no dead-end halts)
    ``mismatched-calibrated`` mismatched, but runs a start-up brake test and keeps learning
    """

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    profiles = INERTIA_PROFILES if profiles is None else profiles
    rows = []
    for name, truth in profiles.items():
        aware = {"braking_gain_floor": BRAKING_GAIN_FLOOR, "sight_m": SIGHT_M}
        harder = Dynamics(truth.accel, None if truth.brake is None else truth.brake * BRAKE_MISMATCH,
                          truth.turn)
        beliefs = {
            "naive": (None, {}),
            "aware": (truth, aware),
            "mismatched": (harder, aware),
            "aware-margin": (truth, {**aware, "stop_margin_m": SAFE_MARGIN}),
            "mismatched-calibrated": (calibrate_braking(truth, harder),
                                      {**aware, "learn_braking": True}),
        }
        for family in families:
            for seed in seeds:
                scenario = replace(make_scenario(family, seed), dynamics=truth)
                for arm in arms:
                    for belief, (dynamics, options) in beliefs.items():
                        row = ShiftMission(family, seed, arm, scenario=scenario,
                                           dynamics=dynamics, **options).run()
                        rows.append({**row, "profile": name, "controller": belief})
    summary = {
        name: {belief: {arm: _inertia_summ([r for r in rows if r["profile"] == name
                                            and r["controller"] == belief and r["arm"] == arm])
                        for arm in arms} for belief in BELIEFS}
        for name in profiles
    }
    return {
        "source": "synthetic simulation (actuator inertia stress test)",
        "seeds": list(seeds), "families": list(families), "arms": list(arms),
        "profiles": {n: {"accel": d.accel, "brake": d.brake, "turn": d.turn}
                     for n, d in profiles.items()},
        "sight_m": SIGHT_M, "braking_gain_floor": BRAKING_GAIN_FLOOR,
        "aggregate": summary,
        "limitations": "Simulator only. The popup hazard appears at 0.9-1.2 m; speed caps use "
                       "that known sight distance. A halt inside the safety margin is terminal.",
        "runs": rows,
    }


RECOVERY_BELIEFS = ("aware", "aware-recovery", "aware-margin-recovery")
RECOVERY_ARMS = ("adaptive-spiking", "contextual")


def recovery_study(seeds: tuple[int, ...] = RECOVERY_SEEDS,
                   profiles: dict[str, Dynamics] | None = None,
                   families: tuple[str, ...] = INERTIA_FAMILIES,
                   arms: tuple[str, ...] = RECOVERY_ARMS) -> dict:
    """Does a gate-checked retreat turn a dead end inside the safety margin into a completion?

    ``aware``                 phase-2b controller: stops where it can and idles if that is inside
    ``aware-recovery``        same, plus the bounded recovery manoeuvre
    ``aware-margin-recovery`` margin-keeping stop (2c) plus recovery, as a backstop
    """

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    profiles = INERTIA_PROFILES if profiles is None else profiles
    rows = []
    for name, truth in profiles.items():
        aware = {"braking_gain_floor": BRAKING_GAIN_FLOOR, "sight_m": SIGHT_M}
        beliefs = {
            "aware": aware,
            "aware-recovery": {**aware, "recovery": True},
            "aware-margin-recovery": {**aware, "stop_margin_m": SAFE_MARGIN, "recovery": True},
        }
        for family in families:
            for seed in seeds:
                scenario = replace(make_scenario(family, seed), dynamics=truth)
                for arm in arms:
                    for belief, options in beliefs.items():
                        row = ShiftMission(family, seed, arm, scenario=scenario,
                                           dynamics=truth, **options).run()
                        rows.append({**row, "profile": name, "controller": belief})
    summary = {
        name: {belief: {arm: _recovery_summ([r for r in rows if r["profile"] == name
                                             and r["controller"] == belief and r["arm"] == arm])
                        for arm in arms} for belief in RECOVERY_BELIEFS}
        for name in profiles
    }
    return {
        "source": "synthetic simulation (recovery manoeuvre inside the safety margin)",
        "seeds": list(seeds), "families": list(families), "arms": list(arms),
        "profiles": {n: {"accel": d.accel, "brake": d.brake, "turn": d.turn}
                     for n, d in profiles.items()},
        "aggregate": summary,
        "limitations": "Simulator only, one circular obstacle, a body that can reverse. The "
                       "recovery needs the obstacle to be observed; it cannot help if the hazard "
                       "is touching the body.",
        "runs": rows,
    }


def _recovery_summ(rows: list[dict]) -> dict:
    base = _inertia_summ(rows)
    entered = [r for r in rows if r["margin_violations"] > 0]
    base.update({
        "entered_margin": len(entered),
        "left_margin": sum(r["margin_exits"] > 0 for r in entered),
        "peak_speed_entering_margin_mps": max((r["margin_peak_speed_mps"] for r in rows),
                                              default=0.0),
        "peak_recovery_speed_mps": max((r["recovery_peak_speed_mps"] for r in rows), default=0.0),
    })
    return base


def main() -> None:  # pragma: no cover - thin artifact writer exercised by CI
    result = shift_benchmark()
    transfer = memory_transfer_study(DEV_SEEDS, FINAL_SEEDS)
    stall = stall_trial()
    inertia = inertia_study()
    recovery = recovery_study()
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    (out / "shift_benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out / "shift_memory_transfer.json").write_text(
        json.dumps(transfer, indent=2) + "\n", encoding="utf-8")
    (out / "shift_stall_trial.json").write_text(json.dumps(stall, indent=2) + "\n", encoding="utf-8")
    (out / "shift_inertia_study.json").write_text(
        json.dumps(inertia, indent=2) + "\n", encoding="utf-8")
    (out / "shift_recovery_study.json").write_text(
        json.dumps(recovery, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"aggregate": result["aggregate"], "paired": result["paired"],
                      "stall": stall["aggregate"],
                      "paired_by_family": result["paired_by_family"],
                      "transfer": transfer["aggregate"],
                      "inertia": inertia["aggregate"],
                      "recovery": recovery["aggregate"]}, indent=2))


if __name__ == "__main__":
    main()
