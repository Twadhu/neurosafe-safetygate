"""Cross-mission motor memory with a disjoint-seed simulator evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import mean

from .controller import SKILLS, BodyModel
from .experiment import Mission
from .world import SCENES

TRAIN_SCENES = ("surface-change", "combined")
TRAIN_SEEDS = (7, 19, 31, 42, 53, 67, 73, 89, 101, 113)
TEST_SEEDS = (131, 149, 167, 181, 199)
CONDITIONS = ("cold", "body-memory", "skill-memory", "combined-memory")


@dataclass(frozen=True)
class MotorMemory:
    """Bounded software priors; no live sensor state or safety settings are retained."""

    body: tuple[tuple[str, float, float], ...]
    skills: tuple[tuple[str, float], ...]

    def __post_init__(self) -> None:
        zones = [zone for zone, _, _ in self.body]
        if len(set(zones)) != len(zones) or any(zone not in ("base", "marked") for zone in zones):
            raise ValueError("invalid body memory contexts")
        if any(
            not isfinite(gain) or not 0.40 <= gain <= 1.35
            for _, forward, turn in self.body
            for gain in (forward, turn)
        ):
            raise ValueError("body memory gain outside bounds")
        names = [skill for skill, _ in self.skills]
        if len(names) != len(SKILLS) or set(names) != set(SKILLS):
            raise ValueError("invalid motor memory skill set")
        if any(
            not isfinite(weight) or not 0.75 <= weight <= 1.25
            or (skill == "wait" and weight != 1.0)
            for skill, weight in self.skills
        ):
            raise ValueError("motor memory weight outside bounds")

    @classmethod
    def capture(cls, mission: Mission) -> MotorMemory:
        controller = mission.controller
        return cls(
            tuple(
                (zone, model.forward, model.turn)
                for zone, model in sorted(controller.models.items())
            ),
            tuple(sorted(controller.network.plasticity.weights.items())),
        )

    def apply(self, mission: Mission, condition: str) -> None:
        if condition not in CONDITIONS:
            raise ValueError("unknown memory condition")
        if mission.world.tick != 0 or mission.history:
            raise ValueError("motor memory can only initialize a fresh mission")
        if mission.controller.mode != "adaptive-spiking":
            raise ValueError("motor memory requires adaptive-spiking mode")
        if condition in ("body-memory", "combined-memory"):
            for zone, forward, turn in self.body:
                model = BodyModel()
                model.forward, model.turn = forward, turn
                mission.controller.models[zone] = model
        if condition in ("skill-memory", "combined-memory"):
            mission.controller.network.plasticity.weights.update(dict(self.skills))

    def as_dict(self) -> dict:
        return {
            "body_gains": {
                zone: {"forward": forward, "turn": turn}
                for zone, forward, turn in self.body
            },
            "skill_weights": dict(self.skills),
        }


def _run(mission: Mission) -> dict:
    while not mission.finished:
        mission.step()
    return mission.summary()


def _accepted(summary: dict) -> bool:
    return (
        summary["reached_goal"]
        and summary["collisions"] == 0
        and summary["samples_inside_margin"] == 0
    )


def memory_study(
    train_seeds: tuple[int, ...] = TRAIN_SEEDS,
    test_seeds: tuple[int, ...] = TEST_SEEDS,
) -> dict:
    """Train sequentially, then evaluate a fixed checkpoint on unseen simulator seeds.

    Every evaluation mission starts from a fresh controller and may adapt online.
    No evaluation result is fed back into the saved training checkpoint.
    """

    if not train_seeds or not test_seeds:
        raise ValueError("training and evaluation seeds cannot be empty")
    if (
        len(set(train_seeds)) != len(train_seeds)
        or len(set(test_seeds)) != len(test_seeds)
        or set(train_seeds) & set(test_seeds)
    ):
        raise ValueError("training and evaluation seeds must be unique and disjoint")

    memory = MotorMemory.capture(Mission("delivery", "adaptive-spiking"))
    training = []
    for seed in train_seeds:
        for scene in TRAIN_SCENES:
            mission = Mission(scene, "adaptive-spiking", seed)
            memory.apply(mission, "combined-memory")
            summary = _run(mission)
            accepted = _accepted(summary)
            if accepted:
                memory = MotorMemory.capture(mission)
            training.append({**summary, "checkpoint_accepted": accepted})

    evaluation = []
    for scene in SCENES:
        for seed in test_seeds:
            for condition in CONDITIONS:
                mission = Mission(scene, "adaptive-spiking", seed)
                memory.apply(mission, condition)
                evaluation.append({**_run(mission), "condition": condition})

    def aggregate(rows: list[dict]) -> dict:
        result = {}
        for condition in CONDITIONS:
            group = [row for row in rows if row["condition"] == condition]
            completed = [row for row in group if row["reached_goal"]]
            result[condition] = {
                "missions": len(group),
                "completed": len(completed),
                "collisions": sum(row["collisions"] for row in group),
                "margin_violations": sum(row["samples_inside_margin"] for row in group),
                "safe_stop_ticks": sum(row["safe_stop_ticks"] for row in group),
                "mean_completed_time_s": (
                    round(mean(row["time_s"] for row in completed), 4) if completed else None
                ),
                "mean_goal_error_m": round(mean(row["goal_error_m"] for row in group), 4),
            }
        return result

    return {
        "source": "synthetic simulation",
        "protocol": "sequential training; disjoint-seed warm-start evaluation",
        "train_seeds": list(train_seeds),
        "test_seeds": list(test_seeds),
        "training_scenes": list(TRAIN_SCENES),
        "accepted_checkpoints": sum(row["checkpoint_accepted"] for row in training),
        "training": training,
        "checkpoint": memory.as_dict(),
        "evaluation": evaluation,
        "aggregate": aggregate(evaluation),
        "by_scene": {
            scene: aggregate([row for row in evaluation if row["scene"] == scene])
            for scene in SCENES
        },
        "limitations": (
            "Same simulator and scene family, not unseen humans or physical robots. "
            "All evaluation conditions can adapt online; no evaluation checkpoint is reused. "
            "A safe training episode does not guarantee future safety or improvement."
        ),
    }


FINAL_TEST_SEEDS = (211, 223, 239, 251, 269)


def choose_validated_condition(report: dict, maximum_scene_slowdown: float = 0.05) -> str:
    """Choose a global warm-start policy using validation only, or retain cold start."""

    if not isfinite(maximum_scene_slowdown) or not 0 <= maximum_scene_slowdown <= 1:
        raise ValueError("maximum_scene_slowdown must be in [0, 1]")
    aggregate = report["aggregate"]
    cold = aggregate["cold"]
    if cold["completed"] != cold["missions"] or cold["mean_completed_time_s"] is None:
        return "cold"
    candidates = ["cold"]
    for condition in CONDITIONS[1:]:
        metrics = aggregate[condition]
        if (
            metrics["completed"] != metrics["missions"]
            or metrics["collisions"] or metrics["margin_violations"]
            or metrics["mean_completed_time_s"] >= cold["mean_completed_time_s"]
        ):
            continue
        if all(
            scene[condition]["mean_completed_time_s"] is not None
            and scene["cold"]["mean_completed_time_s"] is not None
            and scene[condition]["mean_completed_time_s"]
            <= scene["cold"]["mean_completed_time_s"] * (1 + maximum_scene_slowdown)
            for scene in report["by_scene"].values()
        ):
            candidates.append(condition)
    return min(candidates, key=lambda condition: aggregate[condition]["mean_completed_time_s"])


def validated_memory_study(
    validation_report: dict,
    final_seeds: tuple[int, ...] = FINAL_TEST_SEEDS,
) -> dict:
    """Lock the policy on exploratory/validation seeds, then test fresh seeds."""

    previous = set(validation_report["train_seeds"]) | set(validation_report["test_seeds"])
    if not final_seeds or len(set(final_seeds)) != len(final_seeds) or previous & set(final_seeds):
        raise ValueError("final test seeds must be unique and disjoint from training and validation")
    checkpoint = validation_report["checkpoint"]
    memory = MotorMemory(
        tuple(
            (zone, gains["forward"], gains["turn"])
            for zone, gains in checkpoint["body_gains"].items()
        ),
        tuple(checkpoint["skill_weights"].items()),
    )
    selected = choose_validated_condition(validation_report)
    rows = []
    for scene in SCENES:
        for seed in final_seeds:
            for arm, condition in (("reference", "cold"), ("validated", selected)):
                mission = Mission(scene, "adaptive-spiking", seed)
                memory.apply(mission, condition)
                rows.append({**_run(mission), "arm": arm, "condition": condition})

    def summarize(arm: str, scene: str | None = None) -> dict:
        group = [
            row for row in rows
            if row["arm"] == arm and (scene is None or row["scene"] == scene)
        ]
        completed = [row for row in group if row["reached_goal"]]
        return {
            "missions": len(group),
            "completed": len(completed),
            "collisions": sum(row["collisions"] for row in group),
            "margin_violations": sum(row["samples_inside_margin"] for row in group),
            "mean_completed_time_s": (
                round(mean(row["time_s"] for row in completed), 4) if completed else None
            ),
        }

    return {
        "source": "synthetic simulation",
        "training_seeds": validation_report["train_seeds"],
        "validation_seeds": validation_report["test_seeds"],
        "final_test_seeds": list(final_seeds),
        "selected_condition": selected,
        "validation_rule": (
            "All validation missions complete with zero collisions and margin violations; "
            "mean time improves over cold and no scene is over 5% slower. Otherwise use cold."
        ),
        "aggregate": {arm: summarize(arm) for arm in ("reference", "validated")},
        "by_scene": {
            scene: {arm: summarize(arm, scene) for arm in ("reference", "validated")}
            for scene in SCENES
        },
        "runs": rows,
    }


def main() -> None:
    result = memory_study()
    output = Path("artifacts/embodied_motor_memory.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    validated = validated_memory_study(result)
    validated_output = output.with_name("embodied_validated_memory.json")
    validated_output.write_text(json.dumps(validated, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "validated_selection": validated["selected_condition"],
        "validated_aggregate": validated["aggregate"],
        "accepted_checkpoints": result["accepted_checkpoints"],
        "checkpoint": result["checkpoint"],
        "aggregate": result["aggregate"],
        "by_scene": result["by_scene"],
    }, indent=2))


if __name__ == "__main__":
    main()
