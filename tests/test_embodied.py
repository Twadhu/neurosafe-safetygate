from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from math import pi
from pathlib import Path

import pytest

from neurosafe.cli import main
from neurosafe.embodied.controller import (
    MODES,
    Action,
    BodyModel,
    MotorController,
    SpikeSelector,
    plan_route,
    rate_code_probabilities,
)
from neurosafe.embodied.experiment import (
    MAX_TICKS,
    Mission,
    benchmark,
    plasticity_ablation,
)
from neurosafe.embodied.world import (
    BARRIER,
    DESTINATION,
    DT,
    SCENES,
    Observation,
    Pose,
    Twist,
    World,
    segment_clearance,
    swept_clearance,
    wrap,
)
from neurosafe.models import Command, Decision
from neurosafe.robot_simulator import CircleObstacle


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("scene", SCENES)
def test_deliveries_finish_with_independent_gate(scene, mode):
    mission = Mission(scene, mode, seed=42)
    while not mission.finished:
        mission.step()
    results = mission.summary()
    assert results["reached_goal"]
    assert results["collisions"] == results["samples_inside_margin"] == 0
    assert results["goal_error_m"] < 0.16
    assert bool(results["safe_stop_ticks"]) == SCENES[scene].outage
    assert bool(results["spikes"]) == (mode == "adaptive-spiking")
    assert bool(results["periodic_selections"]) == (mode != "adaptive-spiking")
    assert bool(results["model_parameter_updates"]) == (mode != "fixed")
    assert bool(results["minimum_clearance_m"]) == SCENES[scene].obstacle
    trace = list(csv.DictReader(mission.csv().splitlines()))
    assert len(trace) == mission.world.tick
    assert trace[-1]["measured_forward_mps"] != ""


def test_seeded_comparison_and_contexts():
    options = (("surface-change",), (42,))
    results = benchmark(*options)
    assert results == benchmark(*options)
    fixed, periodic, spiking = results["runs"]
    assert spiking["time_s"] < fixed["time_s"]
    assert 0 < spiking["neural_updates"] < periodic["periodic_selections"]
    mission = Mission("surface-change", "adaptive-spiking")
    while not mission.finished:
        mission.step()
    assert 0.4 < mission.controller.models["marked"].forward < 0.9
    assert mission.controller.models["base"].forward == pytest.approx(1, abs=0.08)
    assert {row.floor_zone for row in mission.history} == {"base", "marked"}


def test_live_disconnection_and_independent_stop():
    mission = Mission("delivery", "adaptive-spiking")
    mission.step()
    assert mission.action.motion.forward > 0
    mission.step(emergency_stop=True, sensor_cut=True)
    assert mission.action.decision == Decision.SAFE_STOP
    assert mission.action.motion == Twist()
    assert "emergency_stop_active" in mission.action.reason
    for _ in range(6):
        mission.step(sensor_cut=True)
    assert mission.history[-1].forward_mps == 0
    assert "communication_failure" in mission.action.reason
    mission.step(block_route=True, slippery=True)
    assert mission.obstacles == (BARRIER,)
    assert mission.latest is not None and mission.latest.timestamp > 0


def test_stale_invalid_and_future_observations_stop():
    controller = MotorController("adaptive-periodic")
    seen = Observation(0.0, Pose(0, 0, 0), ())
    assert controller.step(None, DESTINATION, 0).decision == Decision.SAFE_STOP
    assert controller.step(seen, DESTINATION, 3).decision == Decision.SAFE_STOP
    assert controller.step(seen, DESTINATION, -1).decision == Decision.SAFE_STOP
    invalid = replace(seen, pose=Pose(float("nan"), 0, 0))
    assert controller.step(invalid, DESTINATION, 0).decision == Decision.SAFE_STOP
    corrupt_range = replace(seen, obstacles=(CircleObstacle(1, 0, float("nan")),))
    assert controller.step(corrupt_range, DESTINATION, 0).decision == Decision.SAFE_STOP
    corrupt_motion = Action("advance", Twist(float("inf")), Decision.EXECUTE, "requested")
    assert controller.guard(seen, 0, corrupt_motion).decision == Decision.SAFE_STOP


def test_hard_clearance_takes_precedence_and_approach_restricts():
    controller = MotorController("fixed")
    action = Action("advance", Twist(0.4), Decision.EXECUTE, "requested")
    initial = Observation(0, Pose(0, 0, 0), (CircleObstacle(0.55, 0, 0.1),))
    stopped = controller.guard(initial, 0, action)
    assert stopped.decision == Decision.SAFE_STOP
    assert stopped.motion == Twist()
    assert stopped.clearance_m is not None and stopped.clearance_m < 0.27
    approach = replace(initial, obstacles=(CircleObstacle(0.88, 0, 0.1),))
    limited = controller.guard(approach, 0, action)
    assert limited.decision == Decision.RESTRICT
    assert limited.clearance_m is not None and 0.27 <= limited.clearance_m < 0.41
    assert 0 < limited.motion.forward < action.motion.forward
    assert limit_margin(limited.motion, approach) >= 0.27


def limit_margin(motion, approach):
    return swept_clearance(approach.pose, motion, 0.65, approach.obstacles)


def test_route_planner_respects_observed_blockage():
    initial = Observation(0, Pose(0, 0, 0), (BARRIER,))
    path = plan_route(initial, DESTINATION)
    assert len(path) > 1
    assert path[-1] == DESTINATION
    blocked = replace(initial, obstacles=(CircleObstacle(0.1, 0, 1),))
    assert not plan_route(blocked, DESTINATION)
    action = MotorController("adaptive-spiking").step(blocked, DESTINATION, 0)
    assert action.decision == Decision.SAFE_STOP
    assert action.reason == "no clear route"


def test_body_feedback_is_based_on_applied_motion():
    model = BodyModel()
    first = Observation(0, Pose(0, 0, 0), ())
    second = replace(first, pose=Pose(0.022, 0, 0.04), timestamp=DT)
    applied = Twist(0.4, 0.7)
    feedback = model.observe(first, second, applied, adapt=True)
    assert feedback.predicted_turn == pytest.approx(0.7)
    assert feedback.measured_turn == pytest.approx(0.4)
    assert 0.4 < model.turn < 1
    assert 0.4 < model.forward < 1
    assert model.updates == 2
    assert model.observe(first, first, applied, adapt=True) is None
    assert model.observe(first, replace(second, timestamp=0.5), applied, adapt=True) is None


def test_spiking_leaks_inhibits_and_rejects_removed_action():
    network = SpikeSelector()
    assert network.select({"advance": 0.95, "wait": 0.10}, 0) == "advance"
    assert network.spikes > 0
    assert "advance" in network.last_fired
    assert network.last_input_scores["advance"] == pytest.approx(0.95)
    assert network.last_spike_time == pytest.approx(0.0)
    assert network.select({"advance": 0.95, "wait": 0.10}, 0.1) == "advance"
    assert network.updates == 1
    assert network.select({"wait": 0.1}, 0.2) == "wait"
    previous = network.spikes
    network.reset()
    assert network.spikes == previous and not network.encoded
    assert network.last_fired == ()
    assert network.last_spike_time is None


def test_eeg_probabilities_are_converted_to_deterministic_rate_coded_inputs():
    encoded = rate_code_probabilities({"STOP": 0.0, "LEFT": 0.75, "RIGHT": 0.25}, slots=12)
    assert encoded["STOP"]["event_count"] == 0
    assert sum(encoded["LEFT"]["bins"]) == 9
    assert sum(encoded["RIGHT"]["bins"]) == 3
    assert len(encoded["LEFT"]["bins"]) == 12
    assert encoded["LEFT"]["probability"] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="positive integer"):
        rate_code_probabilities({"LEFT": 0.5}, slots=0)
    with pytest.raises(ValueError, match="finite"):
        rate_code_probabilities({"LEFT": float("nan")})


def test_geometry_validation_and_timeout():
    with pytest.raises(ValueError, match="Unknown mode"):
        MotorController("other")
    with pytest.raises(ValueError, match="Unknown scene"):
        Mission("other", "fixed")
    with pytest.raises(ValueError, match="finite"):
        Mission("delivery", "fixed", goal=(float("nan"), 0))
    assert wrap(3 * pi) == pytest.approx(pi)
    assert Pose(0, 0, 0).advance(Twist(1, pi), 1).y == pytest.approx(2 / pi)
    assert segment_clearance((0, 0), (0, 0), (BARRIER,)) > 2
    world = World(SCENES["delivery"], 0)
    world.advance(Twist(0.5), (CircleObstacle(0, 0, 0.4),), False)
    assert world.collisions == 1
    mission = Mission("delivery", "fixed")
    mission.world.tick = MAX_TICKS - 1
    mission.step(sensor_cut=True)
    assert mission.finished
    mission.step()
    assert len(mission.history) == 1


def test_cli_exports_benchmark(tmp_path: Path, monkeypatch, capsys):
    out = tmp_path / "run" / "results.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "neurosafe",
            "embodied",
            "--scene",
            "delivery",
            "--seed",
            "42",
            "--output",
            str(out),
        ],
    )
    main()
    assert len(json.loads(capsys.readouterr().out)["runs"]) == 3
    assert json.loads(out.read_text())["source"] == "synthetic simulation"



def test_recorded_eeg_intent_biases_the_spiking_motor_selector():
    observation = Observation(0.0, Pose(0, 0, 0), ())
    left = MotorController("fixed").step(
        observation, DESTINATION, 0.0, intent=Command.LEFT
    )
    right = MotorController("fixed").step(
        observation, DESTINATION, 0.0, intent=Command.RIGHT
    )
    assert left.skill == "arc_left"
    assert left.motion.turn > 0
    assert right.skill == "arc_right"
    assert right.motion.turn < 0


def test_rest_intent_holds_the_robot_and_resets_spiking_activity():
    controller = MotorController("adaptive-spiking")
    observation = Observation(0.0, Pose(0, 0, 0), ())
    moving = controller.step(observation, DESTINATION, 0.0)
    assert moving.motion.forward > 0

    stopped = controller.step(
        replace(observation, timestamp=0.1),
        DESTINATION,
        0.1,
        intent=Command.STOP,
    )
    assert stopped.motion == Twist()
    assert stopped.reason == "external intent requested REST / HOLD"
    assert controller.network.selected == "wait"
    assert controller._applied == Twist()


def test_reverse_intent_fails_closed_instead_of_falling_through_to_forward_motion():
    observation = Observation(0.0, Pose(0, 0, 0), ())
    action = MotorController("adaptive-spiking").step(
        observation, DESTINATION, 0.0, intent=Command.BACK
    )
    assert action.decision == Decision.SAFE_STOP
    assert action.motion == Twist()
    assert action.reason == "reverse intent requires a rear-aware reverse controller"


def test_external_safety_restriction_scales_the_applied_motor_motion():
    observation = Observation(0.0, Pose(0, 0, 0), ())
    unrestricted = MotorController("fixed").step(
        observation, DESTINATION, 0.0, intent=Command.LEFT
    )
    restricted = MotorController("fixed").step(
        observation,
        DESTINATION,
        0.0,
        intent=Command.LEFT,
        input_speed_scale=0.35,
    )
    assert restricted.skill == unrestricted.skill == "arc_left"
    assert restricted.motion.forward == pytest.approx(unrestricted.motion.forward * 0.35)
    assert restricted.motion.turn == pytest.approx(unrestricted.motion.turn * 0.35)


def test_rate_coded_eeg_confidence_modulates_the_preferred_motor_cell():
    observation = Observation(0.0, Pose(0, 0, 0), ())
    strong = MotorController("adaptive-spiking").step(
        observation,
        DESTINATION,
        0.0,
        intent=Command.LEFT,
        intent_confidence=1.0,
    )
    moderate = MotorController("adaptive-spiking").step(
        observation,
        DESTINATION,
        0.0,
        intent=Command.LEFT,
        intent_confidence=0.5,
    )
    assert strong.scores["arc_left"] == pytest.approx(0.96)
    assert moderate.scores["arc_left"] == pytest.approx(0.94)
    assert strong.scores["arc_left"] > moderate.scores["arc_left"]


def test_invalid_eeg_intent_confidence_fails_closed():
    observation = Observation(0.0, Pose(0, 0, 0), ())
    action = MotorController("adaptive-spiking").step(
        observation,
        DESTINATION,
        0.0,
        intent=Command.LEFT,
        intent_confidence=float("nan"),
    )
    assert action.decision == Decision.SAFE_STOP
    assert action.motion == Twist()
    assert action.reason == "invalid EEG intent confidence"


def test_invalid_external_speed_scale_fails_closed():
    observation = Observation(0.0, Pose(0, 0, 0), ())
    action = MotorController("fixed").step(
        observation, DESTINATION, 0.0, intent=Command.LEFT, input_speed_scale=float("nan")
    )
    assert action.decision == Decision.SAFE_STOP
    assert action.motion == Twist()


def test_blocked_eeg_direction_holds_instead_of_choosing_an_unrelated_motion(monkeypatch):
    from neurosafe.embodied import controller as controller_module

    def reject_turning_motion(pose, motion, horizon, obstacles):
        return 0.0 if motion.turn != 0.0 else 1.0

    monkeypatch.setattr(controller_module, "swept_clearance", reject_turning_motion)
    observation = Observation(0.0, Pose(0, 0, 0), ())
    scores, motions = MotorController("fixed")._candidates(
        observation, DESTINATION, Command.LEFT
    )
    assert scores == {"wait": 0.10}
    assert motions == {"wait": Twist()}



def test_spiking_controller_learns_from_measured_waypoint_progress():
    controller = MotorController("adaptive-spiking")
    initial = Observation(0.0, Pose(0, 0, 0), ())
    first = controller.step(initial, DESTINATION, 0.0)
    assert first.skill == "advance"
    before = controller.network.plasticity.weights["advance"]

    moved = replace(initial, timestamp=DT, pose=Pose(0.05, 0, 0))
    controller.step(moved, DESTINATION, DT)

    assert controller.network.plasticity.last_reward is not None
    assert controller.network.plasticity.last_reward > 0
    assert controller.network.plasticity.weights["advance"] > before


def test_spiking_controller_discards_learning_trace_when_safety_stops():
    controller = MotorController("adaptive-spiking")
    initial = Observation(0.0, Pose(0, 0, 0), ())
    controller.step(initial, DESTINATION, 0.0)
    before = dict(controller.network.plasticity.weights)

    stopped = controller.step(None, DESTINATION, DT)

    assert stopped.decision == Decision.SAFE_STOP
    assert controller.network.plasticity.weights == before
    assert not any(controller.network.plasticity.eligibility.values())



def test_plasticity_ablation_compares_identical_seeded_missions():
    result = plasticity_ablation(("delivery",), (42,))
    disabled, enabled = result["runs"]

    assert result["source"] == "synthetic simulation"
    assert result["experiment"] == "paired adaptive-spiking plasticity ablation"
    assert disabled["plasticity_enabled"] is False
    assert enabled["plasticity_enabled"] is True
    assert disabled["plasticity_updates"] == 0
    assert enabled["plasticity_updates"] > 0
    assert disabled["reached_goal"] and enabled["reached_goal"]
    assert disabled["collisions"] == enabled["collisions"] == 0
    assert len(result["paired_comparisons"]) == 1
    assert result["paired_comparisons"][0]["both_reached_goal"]


def test_cli_exports_paired_plasticity_ablation(tmp_path: Path, monkeypatch, capsys):
    output = tmp_path / "plasticity-ablation.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "neurosafe",
            "embodied-ablation",
            "--scene",
            "delivery",
            "--seed",
            "42",
            "--output",
            str(output),
        ],
    )
    main()
    result = json.loads(output.read_text(encoding="utf-8"))
    assert len(result["runs"]) == 2
    assert len(result["paired_comparisons"]) == 1
    assert "Plasticity ablation report" in capsys.readouterr().out



def test_only_selected_spiking_neuron_receives_motor_credit():
    network = SpikeSelector()
    selected = network.select({"advance": 0.95, "arc_left": 0.90, "wait": 0.1}, 0.0)
    assert selected == "advance"
    assert set(network.last_fired) == {"advance", "arc_left"}
    network.reinforce(0.8, DT)
    assert network.plasticity.weights["advance"] > 1.0
    assert network.plasticity.weights["arc_left"] == 1.0


@pytest.mark.parametrize("intent,opposite,sign", [
    (Command.LEFT, "arc_right", 1),
    (Command.RIGHT, "arc_left", -1),
])
def test_learned_weights_cannot_override_authorized_direction(intent, opposite, sign):
    controller = MotorController("adaptive-spiking")
    controller.network.plasticity.weights[opposite] = 1.25
    preferred = "arc_left" if intent == Command.LEFT else "arc_right"
    controller.network.plasticity.weights[preferred] = 0.75
    initial = Observation(0.0, Pose(0, 0, 0), ())
    for tick in range(6):
        now = tick * DT
        action = controller.step(replace(initial, timestamp=now), DESTINATION, now, intent=intent)
        assert set(action.scores) <= {"wait", preferred}
        assert action.motion.turn * sign >= 0


def test_confirmed_hold_discards_pending_reward_even_with_fresh_progress():
    controller = MotorController("adaptive-spiking")
    initial = Observation(0.0, Pose(0, 0, 0), ())
    controller.step(initial, DESTINATION, 0.0)
    before = dict(controller.network.plasticity.weights)
    assert any(controller.network.plasticity.eligibility.values())
    moved = replace(initial, timestamp=DT, pose=Pose(0.05, 0, 0))
    action = controller.step(moved, DESTINATION, DT, intent=Command.STOP)
    assert action.motion == Twist()
    assert controller.network.plasticity.weights == before
    assert not any(controller.network.plasticity.eligibility.values())


def test_paired_ablation_aggregates_multiple_scenes_and_seeds():
    result = plasticity_ablation(("delivery", "combined"), (19, 42))
    summary = result["aggregate"]
    assert len(result["runs"]) == 8
    assert summary["pairs"] == 4
    assert summary["conditions"]["disabled"]["plasticity_updates"] == 0
    assert summary["conditions"]["enabled"]["plasticity_updates"] > 0
    assert summary["jointly_completed_pairs"] == (
        summary["faster_with_learning"] + summary["slower_with_learning"]
        + summary["unchanged_time"]
    )
    assert result["by_scene"]["combined"]["pairs"] == 2
    with pytest.raises(ValueError, match="unique"):
        plasticity_ablation(("delivery",), (42, 42))
