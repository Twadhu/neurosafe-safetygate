from dataclasses import replace
from pathlib import Path

import pytest

from neurosafe.embodied.checkpoint import build_motor_controller
from neurosafe.embodied.controller import CRUISE_MPS, MAX_TURN_RPS, MotorController
from neurosafe.embodied.shift import ShiftMission, make_scenario
from neurosafe.embodied.world import Observation, Pose
from neurosafe.safety_gate import SafetyGateConfig
from neurosafe.wheelchair import PROFILES, WheelchairProfile, get_profile

ROOT = Path(__file__).resolve().parents[1]


def test_profile_lookup_is_forgiving_and_strict():
    assert get_profile("") is None
    assert get_profile(None) is None
    assert get_profile("none") is None
    assert get_profile(" WheelChair ") is PROFILES["wheelchair"]
    with pytest.raises(ValueError, match="unknown platform profile"):
        get_profile("scooter")


def test_stopping_distance_follows_physics():
    profile = WheelchairProfile(cruise_mps=0.4, brake_mps2=0.5)
    assert profile.stopping_distance_m() == pytest.approx(0.16)
    assert profile.stopping_distance_m(0.2) == pytest.approx(0.04)


@pytest.mark.parametrize(
    "changes",
    [
        {"cruise_mps": 0.0},
        {"brake_mps2": -1.0},
        {"cruise_mps": float("nan")},
        {"stop_margin_m": -0.1},
        {"restricted_speed_scale": 1.5},
        {"cruise_mps": CRUISE_MPS + 0.1},  # a profile may only lower the planner limits
        {"max_turn_rps": MAX_TURN_RPS + 0.1},
        {"min_obstacle_distance_m": 0.2},  # braking distance plus margin does not fit inside it
    ],
)
def test_profile_rejects_unsafe_values(changes):
    with pytest.raises(ValueError):
        replace(WheelchairProfile(), **changes)


def test_apply_to_only_makes_the_gate_stricter():
    profile = WheelchairProfile()
    lab = SafetyGateConfig()
    chair = profile.apply_to(lab)
    assert chair.normal_speed_mps == profile.cruise_mps < lab.normal_speed_mps
    assert chair.minimum_obstacle_distance_m == profile.min_obstacle_distance_m
    # Confidence thresholds are never touched by a platform profile.
    assert (chair.execute_threshold, chair.restrict_threshold, chair.maximum_entropy) == (
        lab.execute_threshold, lab.restrict_threshold, lab.maximum_entropy)
    strict = replace(lab, normal_speed_mps=0.2, minimum_obstacle_distance_m=0.9,
                     restricted_speed_scale=0.1, execute_threshold=0.95)
    assert profile.apply_to(strict) == strict


def test_wheelchair_json_matches_the_profile():
    lab = SafetyGateConfig.from_json(ROOT / "config" / "default.json")
    shipped = SafetyGateConfig.from_json(ROOT / "config" / "wheelchair.json")
    assert shipped == PROFILES["wheelchair"].apply_to(lab)


def test_factory_without_profile_keeps_the_earlier_controller():
    for kind in ("adaptive", "contextual"):
        controller, _ = build_motor_controller(kind, SafetyGateConfig())
        assert controller.dynamics is None
        assert controller.cruise_mps == CRUISE_MPS
        assert controller.max_turn_rps == MAX_TURN_RPS
        assert controller.command_cap_mps is None


def test_factory_with_profile_sets_inertia_and_limits():
    profile = PROFILES["wheelchair"]
    for kind in ("adaptive", "contextual"):
        controller, _ = build_motor_controller(kind, SafetyGateConfig(), profile=profile)
        assert controller.dynamics == profile.dynamics
        assert controller.cruise_mps == profile.cruise_mps
        assert controller.max_turn_rps == profile.max_turn_rps
        assert controller.command_cap_mps == pytest.approx(profile.command_cap_mps)
        assert controller.stop_margin_m == profile.stop_margin_m


@pytest.mark.parametrize("name", ["cruise_mps", "max_turn_rps"])
@pytest.mark.parametrize("value", [0.0, -0.1, float("inf"), 5.0])
def test_controller_rejects_bad_planner_limits(name, value):
    with pytest.raises(ValueError):
        MotorController("adaptive-spiking", **{name: value})


def test_planner_never_asks_for_more_than_the_profile_allows():
    profile = PROFILES["wheelchair"]
    controller, _ = build_motor_controller("adaptive", SafetyGateConfig(), profile=profile)
    # Far from the goal and turned away from it: it wants both a fast advance and a hard pivot.
    for heading in (0.0, 1.0, 2.5, -2.5):
        observation = Observation(0.0, Pose(0.0, 0.0, heading), (), False, "base")
        action = controller.step(observation, (4.8, 0.0), 0.0)
        assert 0.0 <= action.motion.forward <= profile.command_cap_mps + 1e-9
        assert abs(action.motion.turn) <= profile.max_turn_rps + 1e-9


@pytest.mark.parametrize("family", ["mud-ice", "popup", "blocked-mud"])
def test_chair_completes_missions_without_collision(family):
    profile = PROFILES["wheelchair"]
    options = {k: v for k, v in profile.controller_options().items() if k != "dynamics"}
    scenario = replace(make_scenario(family, 8000), dynamics=profile.dynamics)
    row = ShiftMission(family, 8000, "contextual", scenario=scenario,
                       dynamics=profile.dynamics, max_ticks=1200, **options).run()
    assert row["reached_goal"]
    assert row["collisions"] == 0
    assert row["margin_violations"] == 0
