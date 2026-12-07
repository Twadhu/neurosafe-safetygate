"""Run equivalent simulated delivery missions and export step-level evidence."""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict, dataclass, fields, replace
from math import hypot, isfinite
from statistics import mean, median

from ..models import Decision
from .controller import MODES, SAFE_MARGIN, Action, MotorController
from .world import (
    BARRIER,
    BARRIER_TIME,
    DESTINATION,
    OUTAGE_END,
    OUTAGE_START,
    SCENES,
    CircleObstacle,
    Observation,
    Point,
    Twist,
    World,
    segment_clearance,
)

MAX_TICKS = 420


@dataclass(frozen=True)
class Record:
    time_s: float
    x: float
    y: float
    heading_rad: float
    skill: str
    decision: str
    reason: str
    forward_mps: float
    turn_rad_s: float
    clearance_m: float | None
    sensor_age_s: float | None
    floor_zone: str
    predicted_forward_gain: float
    predicted_turn_gain: float
    predicted_forward_mps: float | None
    measured_forward_mps: float | None
    predicted_turn_rad_s: float | None
    measured_turn_rad_s: float | None
    events: int
    spikes: int
    neural_updates: int
    plasticity_updates: int
    positive_plasticity_updates: int
    negative_plasticity_updates: int
    last_motor_reward: float | None
    skill_weights_json: str


class Mission:
    """A live simulation session with explicit state and a reproducible sensor seed."""

    def __init__(
        self,
        scene: str,
        mode: str,
        seed: int = 42,
        goal: Point = DESTINATION,
        *,
        plasticity_enabled: bool = True,
    ) -> None:
        if scene not in SCENES:
            raise ValueError(f"Unknown scene: {scene}")
        if not all(isfinite(coordinate) for coordinate in goal):
            raise ValueError("The destination must be finite")
        self.scene_name = scene
        self.seed = seed
        self.scenario = SCENES[scene]
        self.world = World(self.scenario, seed)
        self.controller = MotorController(
            mode,
            plasticity_enabled=plasticity_enabled and mode == "adaptive-spiking",
        )
        self.goal = goal
        self.history: list[Record] = []
        self.latest: Observation | None = None
        self.obstacles: tuple[CircleObstacle, ...] = ()
        self.action = Action("wait", Twist(), Decision.EXECUTE, "ready")
        self.finished = False

    @property
    def reached_goal(self) -> bool:
        return hypot(self.goal[0] - self.world.pose.x, self.goal[1] - self.world.pose.y) <= 0.15

    def step(
        self,
        *,
        block_route: bool = False,
        sensor_cut: bool = False,
        slippery: bool = False,
        emergency_stop: bool = False,
    ) -> None:
        if self.finished:
            return
        now = self.world.time
        blocked = block_route or self.scenario.obstacle and now >= BARRIER_TIME
        self.obstacles = (BARRIER,) if blocked else ()
        disconnected = sensor_cut or self.scenario.outage and OUTAGE_START <= now < OUTAGE_END
        if not disconnected:
            self.latest = self.world.observe(self.obstacles, emergency_stop)

        if emergency_stop:
            # The stop switch is independent of the range/pose data link.
            observed = self.latest or Observation(-1.0, self.world.pose, ())
            observed = replace(observed, emergency_stop=True)
        else:
            observed = self.latest

        self.action = self.controller.step(observed, self.goal, now)
        self.world.advance(self.action.motion, self.obstacles, slippery or self.scenario.surface)
        pose = self.world.pose
        clearance = segment_clearance(pose.point, pose.point, self.obstacles)
        model = self.controller.model
        feedback = self.controller.feedback
        plasticity = self.controller.network.plasticity
        self.history.append(
            Record(
                time_s=now,
                x=pose.x,
                y=pose.y,
                heading_rad=pose.heading,
                skill=self.action.skill,
                decision=self.action.decision.value,
                reason=self.action.reason,
                forward_mps=self.action.motion.forward,
                turn_rad_s=self.action.motion.turn,
                clearance_m=clearance if isfinite(clearance) else None,
                sensor_age_s=round(now - self.latest.timestamp, 8) if self.latest else None,
                floor_zone=self.controller.zone,
                predicted_forward_gain=model.forward,
                predicted_turn_gain=model.turn,
                predicted_forward_mps=feedback.predicted_forward if feedback else None,
                measured_forward_mps=feedback.measured_forward if feedback else None,
                predicted_turn_rad_s=feedback.predicted_turn if feedback else None,
                measured_turn_rad_s=feedback.measured_turn if feedback else None,
                events=self.controller.network.events,
                spikes=self.controller.network.spikes,
                neural_updates=self.controller.network.updates,
                plasticity_updates=plasticity.update_count,
                positive_plasticity_updates=plasticity.positive_update_count,
                negative_plasticity_updates=plasticity.negative_update_count,
                last_motor_reward=plasticity.last_reward,
                skill_weights_json=json.dumps(plasticity.weights, sort_keys=True),
            )
        )
        self.finished = (
            self.reached_goal or self.world.tick >= MAX_TICKS or bool(self.world.collisions)
        )

    def summary(self) -> dict:
        clearance = [row.clearance_m for row in self.history if row.clearance_m is not None]
        missed_margin = sum(value < SAFE_MARGIN for value in clearance)
        return {
            "scene": self.scene_name,
            "mode": self.controller.mode,
            "seed": self.seed,
            "reached_goal": self.reached_goal,
            "finished": self.finished,
            "time_s": self.world.time,
            "goal_error_m": round(
                hypot(self.goal[0] - self.world.pose.x, self.goal[1] - self.world.pose.y), 4
            ),
            "collisions": self.world.collisions,
            "minimum_clearance_m": round(min(clearance), 4) if clearance else None,
            "samples_inside_margin": missed_margin,
            "safe_stop_ticks": sum(
                row.decision == Decision.SAFE_STOP.value for row in self.history
            ),
            "model_parameter_updates": sum(
                model.updates for model in self.controller.models.values()
            ),
            "periodic_selections": self.controller.periodic_evaluations,
            "neural_updates": self.controller.network.updates,
            "encoded_events": self.controller.network.events,
            "spikes": self.controller.network.spikes,
            "plasticity_enabled": self.controller.network.plasticity_enabled,
            "plasticity_updates": self.controller.network.plasticity.update_count,
            "positive_plasticity_updates": self.controller.network.plasticity.positive_update_count,
            "negative_plasticity_updates": self.controller.network.plasticity.negative_update_count,
            "last_motor_reward": self.controller.network.plasticity.last_reward,
            "final_skill_weights": dict(self.controller.network.plasticity.weights),
        }

    def csv(self) -> str:
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=[column.name for column in fields(Record)])
        writer.writeheader()
        writer.writerows(asdict(item) for item in self.history)
        return buffer.getvalue()


def benchmark(scenes: tuple[str, ...], seeds: tuple[int, ...]) -> dict:
    results = []
    for scene in scenes:
        for seed in seeds:
            for mode in MODES:
                mission = Mission(scene, mode, seed)
                while not mission.finished:
                    mission.step()
                results.append(mission.summary())
    return {"source": "synthetic simulation", "runs": results}


def plasticity_ablation(scenes: tuple[str, ...], seeds: tuple[int, ...]) -> dict:
    """Compare identical adaptive-spiking missions with learning on and off."""

    if not scenes or not seeds:
        raise ValueError("scenes and seeds cannot be empty")
    if len(set(scenes)) != len(scenes) or len(set(seeds)) != len(seeds):
        raise ValueError("scenes and seeds must be unique")
    runs = []
    comparisons = []
    for scene in scenes:
        for seed in seeds:
            paired = {}
            for enabled in (False, True):
                mission = Mission(
                    scene,
                    "adaptive-spiking",
                    seed,
                    plasticity_enabled=enabled,
                )
                while not mission.finished:
                    mission.step()
                summary = mission.summary()
                paired[enabled] = summary
                runs.append(summary)
            without_learning = paired[False]
            with_learning = paired[True]
            comparisons.append(
                {
                    "scene": scene,
                    "seed": seed,
                    "completion_time_delta_s": round(
                        with_learning["time_s"] - without_learning["time_s"], 4
                    ),
                    "goal_error_delta_m": round(
                        with_learning["goal_error_m"] - without_learning["goal_error_m"], 4
                    ),
                    "collision_delta": (
                        with_learning["collisions"] - without_learning["collisions"]
                    ),
                    "safe_stop_delta": (
                        with_learning["safe_stop_ticks"] - without_learning["safe_stop_ticks"]
                    ),
                    "margin_violation_delta": (
                        with_learning["samples_inside_margin"]
                        - without_learning["samples_inside_margin"]
                    ),
                    "both_reached_goal": bool(
                        with_learning["reached_goal"] and without_learning["reached_goal"]
                    ),
                }
            )
    return {
        "source": "synthetic simulation",
        "experiment": "paired adaptive-spiking plasticity ablation",
        "interpretation": (
            "A simulator comparison only. It does not establish EEG decoding accuracy, "
            "physical-robot performance or clinical benefit."
        ),
        "runs": runs,
        "paired_comparisons": comparisons,
        "aggregate": _aggregate_ablation(runs, comparisons),
        "by_scene": {
            scene: _aggregate_ablation(
                [run for run in runs if run["scene"] == scene],
                [pair for pair in comparisons if pair["scene"] == scene],
            )
            for scene in scenes
        },
    }


def _aggregate_ablation(runs: list[dict], comparisons: list[dict]) -> dict:
    """Summarize paired outcomes without treating failed missions as fast successes."""

    successful_pairs = [pair for pair in comparisons if pair["both_reached_goal"]]
    time_deltas = [pair["completion_time_delta_s"] for pair in successful_pairs]
    conditions = {}
    for enabled in (False, True):
        group = [run for run in runs if run["plasticity_enabled"] == enabled]
        completed = [run for run in group if run["reached_goal"]]
        conditions["enabled" if enabled else "disabled"] = {
            "missions": len(group),
            "completed": len(completed),
            "completion_rate": round(len(completed) / len(group), 4),
            "collisions": sum(run["collisions"] for run in group),
            "margin_violations": sum(run["samples_inside_margin"] for run in group),
            "safe_stop_ticks": sum(run["safe_stop_ticks"] for run in group),
            "mean_completed_time_s": (
                round(mean(run["time_s"] for run in completed), 4) if completed else None
            ),
            "mean_goal_error_m": round(mean(run["goal_error_m"] for run in group), 4),
            "plasticity_updates": sum(run["plasticity_updates"] for run in group),
        }
    return {
        "pairs": len(comparisons),
        "jointly_completed_pairs": len(successful_pairs),
        "conditions": conditions,
        "mean_paired_time_delta_s": round(mean(time_deltas), 4) if time_deltas else None,
        "median_paired_time_delta_s": round(median(time_deltas), 4) if time_deltas else None,
        "faster_with_learning": sum(delta < 0 for delta in time_deltas),
        "slower_with_learning": sum(delta > 0 for delta in time_deltas),
        "unchanged_time": sum(delta == 0 for delta in time_deltas),
        "collision_delta": sum(pair["collision_delta"] for pair in comparisons),
        "margin_violation_delta": sum(pair["margin_violation_delta"] for pair in comparisons),
    }
