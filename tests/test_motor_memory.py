from dataclasses import replace

import pytest

from neurosafe.embodied.experiment import Mission
from neurosafe.embodied.memory import (
    CONDITIONS,
    MotorMemory,
    choose_validated_condition,
    memory_study,
    validated_memory_study,
)


def test_motor_memory_transfers_only_bounded_priors_to_fresh_missions():
    source = Mission("delivery", "adaptive-spiking")
    source.controller.model.forward = 0.65
    source.controller.network.plasticity.weights["advance"] = 1.12
    memory = MotorMemory.capture(source)

    body = Mission("delivery", "adaptive-spiking")
    memory.apply(body, "body-memory")
    assert body.controller.model.forward == 0.65
    assert body.controller.network.plasticity.weights["advance"] == 1.0
    assert body.controller.model.updates == 0

    skill = Mission("delivery", "adaptive-spiking")
    memory.apply(skill, "skill-memory")
    assert skill.controller.model.forward == 1.0
    assert skill.controller.network.plasticity.weights["advance"] == 1.12
    assert not any(skill.controller.network.plasticity.eligibility.values())

    body.controller.model.forward = 1.0
    assert memory.as_dict()["body_gains"]["base"]["forward"] == 0.65
    body.step()
    with pytest.raises(ValueError, match="fresh"):
        memory.apply(body, "combined-memory")


def test_motor_memory_rejects_invalid_checkpoints_and_modes():
    memory = MotorMemory.capture(Mission("delivery", "adaptive-spiking"))
    with pytest.raises(ValueError, match="contexts"):
        replace(memory, body=(("unknown", 1.0, 1.0),))
    with pytest.raises(ValueError, match="gain"):
        replace(memory, body=(("base", float("nan"), 1.0),))
    with pytest.raises(ValueError, match="skill set"):
        replace(memory, skills=())
    with pytest.raises(ValueError, match="weight"):
        replace(memory, skills=tuple((skill, 2.0) for skill, _ in memory.skills))
    with pytest.raises(ValueError, match="condition"):
        memory.apply(Mission("delivery", "adaptive-spiking"), "unknown")
    with pytest.raises(ValueError, match="adaptive-spiking"):
        memory.apply(Mission("delivery", "fixed"), "combined-memory")


def test_memory_study_separates_training_and_evaluation():
    report = memory_study((7,), (131,))
    assert report["source"] == "synthetic simulation"
    assert report["train_seeds"] == [7]
    assert report["test_seeds"] == [131]
    assert len(report["training"]) == 2
    assert report["accepted_checkpoints"] > 0
    assert len(report["evaluation"]) == 20
    assert set(report["aggregate"]) == set(CONDITIONS)
    assert all(row["seed"] == 131 for row in report["evaluation"])
    assert all(row["seed"] == 7 for row in report["training"])
    assert all(row["missions"] == 5 for row in report["aggregate"].values())
    with pytest.raises(ValueError, match="disjoint"):
        memory_study((7,), (7,))
    with pytest.raises(ValueError, match="empty"):
        memory_study((), (131,))



def test_validation_gate_rejects_fast_but_regressive_or_unsafe_memory():
    def metrics(time, collisions=0):
        return {
            "missions": 5, "completed": 5, "collisions": collisions,
            "margin_violations": 0, "mean_completed_time_s": time,
        }

    report = {
        "aggregate": {
            "cold": metrics(10), "body-memory": metrics(9, 1),
            "skill-memory": metrics(9.5), "combined-memory": metrics(8),
        },
        "by_scene": {
            "combined": {
                "cold": metrics(10), "body-memory": metrics(9),
                "skill-memory": metrics(10.2), "combined-memory": metrics(11),
            },
        },
    }
    assert choose_validated_condition(report) == "skill-memory"
    report["aggregate"]["skill-memory"]["collisions"] = 1
    assert choose_validated_condition(report) == "cold"
    with pytest.raises(ValueError, match="slowdown"):
        choose_validated_condition(report, -0.1)


def test_validated_memory_uses_new_final_test_seeds():
    report = memory_study((7,), (131,))
    final = validated_memory_study(report, (211,))
    assert final["final_test_seeds"] == [211]
    assert final["selected_condition"] in CONDITIONS
    assert len(final["runs"]) == 10
    assert all(row["seed"] == 211 for row in final["runs"])
    with pytest.raises(ValueError, match="disjoint"):
        validated_memory_study(report, (131,))
