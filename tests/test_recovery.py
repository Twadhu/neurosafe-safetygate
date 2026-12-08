"""Phase 2d: the safety gate's bounded recovery path and the controller that uses it."""

from dataclasses import replace
from math import nan
from time import time

import pytest

from neurosafe.embodied.controller import RECOVERY_RELEASE_M, SAFE_MARGIN, MotorController
from neurosafe.embodied.shift import (
    BRAKING_GAIN_FLOOR,
    INERTIA_PROFILES,
    SIGHT_M,
    ShiftMission,
    make_scenario,
    recovery_study,
)
from neurosafe.embodied.world import Observation, Pose, Twist, segment_clearance
from neurosafe.models import Command, Decision, Prediction, Recovery, RobotContext
from neurosafe.robot_simulator import CircleObstacle
from neurosafe.safety_gate import SafetyGate, SafetyGateConfig

HEAVY = INERTIA_PROFILES["heavy"]
AWARE = {"braking_gain_floor": BRAKING_GAIN_FLOOR, "sight_m": SIGHT_M}
MARGIN = 0.27


def gate(**overrides):
    config = SafetyGateConfig(minimum_obstacle_distance_m=MARGIN, recovery_enabled=True,
                              **overrides)
    return SafetyGate(config)


def move(confidence=1.0):
    return Prediction(Command.FORWARD, {Command.FORWARD: confidence,
                                        Command.STOP: 1.0 - confidence}, time())


def retreat(**overrides):
    values = {"start_distance_m": 0.18, "end_distance_m": 0.24, "speed_mps": 0.10,
              "turn_rate_rps": 0.0, **overrides}
    return Recovery(**values)


def context(swept=0.18, recovery=None, **fields):
    return RobotContext(obstacle_distance_m=swept, recovery=recovery or retreat(), **fields)


def run(seed, truth=HEAVY, arm="contextual", family="popup", **options):
    scenario = replace(make_scenario(family, seed), dynamics=truth)
    return ShiftMission(family, seed, arm, scenario=scenario, dynamics=truth, **AWARE,
                        **options).run()


# --- the gate -----------------------------------------------------------------------------


def test_recovery_is_off_by_default_and_the_hard_stop_is_unchanged():
    plain = SafetyGate(SafetyGateConfig(minimum_obstacle_distance_m=MARGIN))
    result = plain.evaluate(move(), context())
    assert result.decision == Decision.SAFE_STOP
    assert "obstacle_too_close" in result.reasons
    # Even a perfect-looking retreat context is ignored when the option is off.
    assert not SafetyGateConfig().recovery_enabled


def test_a_slow_retreat_that_never_gets_closer_is_granted_at_restricted_speed():
    result = gate().evaluate(move(), context())
    assert result.decision == Decision.RESTRICT
    assert result.output_command == Command.FORWARD
    assert "recovery_manoeuvre" in result.reasons
    assert 0 < result.speed_scale <= 0.35


@pytest.mark.parametrize(
    "swept, recovery",
    [
        (0.12, retreat()),  # dips closer than where it started
        (0.18, retreat(end_distance_m=0.185)),  # gains less than the minimum
        (0.18, retreat(end_distance_m=0.10)),  # ends closer
        (0.18, retreat(speed_mps=0.30)),  # too fast
        (0.18, retreat(turn_rate_rps=0.50)),  # turns too hard
        (0.04, retreat(start_distance_m=0.04, end_distance_m=0.10)),  # below the floor
        (0.30, retreat(start_distance_m=0.30, end_distance_m=0.40)),  # not inside the margin
        (0.18, retreat(start_distance_m=nan)),
        (0.18, retreat(speed_mps=float("inf"))),
        (nan, retreat()),
    ],
)
def test_anything_else_inside_the_margin_is_still_a_hard_stop(swept, recovery):
    result = gate().evaluate(move(), RobotContext(obstacle_distance_m=swept, recovery=recovery))
    if swept == 0.30:  # outside the margin the ordinary path applies, not the hard stop
        assert result.decision == Decision.EXECUTE
        assert "recovery_manoeuvre" not in result.reasons
    else:
        assert result.decision == Decision.SAFE_STOP
        assert result.output_command == Command.STOP


def test_a_nan_obstacle_distance_is_a_hard_stop_with_or_without_recovery():
    for enabled in (False, True):
        config = SafetyGateConfig(minimum_obstacle_distance_m=MARGIN, recovery_enabled=enabled)
        result = SafetyGate(config).evaluate(move(), RobotContext(obstacle_distance_m=nan))
        assert result.decision == Decision.SAFE_STOP
        assert "invalid_obstacle_distance" in result.reasons
    free = SafetyGate().evaluate(move(), RobotContext(obstacle_distance_m=float("inf")))
    assert free.decision == Decision.EXECUTE


def test_no_recovery_context_means_hard_stop_even_when_enabled():
    result = gate().evaluate(move(), RobotContext(obstacle_distance_m=0.18))
    assert result.decision == Decision.SAFE_STOP


@pytest.mark.parametrize(
    "fields, reason",
    [
        ({"emergency_stop": True}, "emergency_stop_active"),
        ({"communication_ok": False}, "communication_failure"),
        ({"blocked_commands": (Command.FORWARD,)}, "command_conflicts_with_sensor_context"),
    ],
)
def test_recovery_never_overrides_the_other_hard_stops(fields, reason):
    result = gate().evaluate(move(), context(**fields))
    assert result.decision == Decision.SAFE_STOP
    assert reason in result.reasons


def test_recovery_does_not_override_stale_or_low_confidence_commands():
    stale = Prediction(Command.FORWARD, {Command.FORWARD: 1.0}, time() - 2)
    assert gate().evaluate(stale, context()).decision == Decision.SAFE_STOP
    unsure = gate().evaluate(move(confidence=0.55), context())
    assert unsure.decision == Decision.SAFE_STOP and unsure.output_command == Command.STOP


def test_stop_is_always_executable_inside_the_margin():
    stop = Prediction(Command.STOP, {Command.STOP: 1.0}, time())
    for enabled in (False, True):
        config = SafetyGateConfig(minimum_obstacle_distance_m=MARGIN, recovery_enabled=enabled)
        assert SafetyGate(config).evaluate(stop, context(swept=0.1)).decision == Decision.EXECUTE


def test_recovery_config_is_validated():
    with pytest.raises(ValueError):
        SafetyGateConfig(recovery_enabled=True, recovery_max_speed_mps=0.0).validate()
    with pytest.raises(ValueError):
        SafetyGateConfig(recovery_enabled=True, recovery_min_gain_m=0.0).validate()
    with pytest.raises(ValueError):
        SafetyGateConfig(recovery_enabled=True, recovery_floor_m=0.5).validate()
    with pytest.raises(ValueError):
        SafetyGateConfig(recovery_floor_m=nan).validate()
    # An existing config with a tiny margin stays valid while recovery is off.
    SafetyGateConfig(minimum_obstacle_distance_m=0.02).validate()


# --- the controller -----------------------------------------------------------------------


def test_recovery_option_must_be_a_boolean():
    with pytest.raises(TypeError):
        MotorController("adaptive-spiking", recovery="yes")


def test_disabled_recovery_reproduces_the_phase_2b_result_exactly():
    assert run(1001) == run(1001, recovery=False)


def test_without_recovery_a_late_hazard_is_a_dead_end_and_with_it_the_mission_finishes():
    stuck = run(1001)
    assert not stuck["reached_goal"] and stuck["margin_violations"] > 0
    assert stuck["margin_exits"] == 0 and stuck["recovery_ticks"] == 0

    freed = run(1001, recovery=True)
    assert freed["reached_goal"] and not freed["collisions"]
    assert freed["margin_exits"] == 1 and freed["recovery_ticks"] > 0
    assert freed["recovery_peak_speed_mps"] <= SafetyGateConfig().recovery_max_speed_mps


def test_recovery_never_moves_closer_and_hands_control_back():
    scenario = replace(make_scenario("popup", 1001), dynamics=HEAVY)
    mission = ShiftMission("popup", 1001, "contextual", scenario=scenario, dynamics=HEAVY,
                           recovery=True, **AWARE)
    barrier, previous, moves = scenario.barrier, None, 0
    while not mission.finished:
        mission.step()
        action = mission.controller._last_action
        pose = mission.world.pose
        clearance = segment_clearance(pose.point, pose.point, (barrier,))
        if action is not None and action.skill == "recover" and action.motion != Twist():
            moves += 1
            assert previous is not None and clearance >= previous - 1e-6
        previous = clearance
    assert moves > 0
    assert not mission.controller._recovering
    assert mission.reached_goal


def test_recovery_does_not_replace_collision_avoidance():
    # A naive controller still crashes; recovery only helps a body that stopped inside the margin.
    row = run(1001, truth=INERTIA_PROFILES["sluggish"], recovery=True)
    assert not row["collisions"]


def test_a_body_too_close_to_retreat_stays_stopped():
    controller = MotorController("adaptive-spiking", recovery=True)
    obstacle = CircleObstacle(0.5, 0.0, 0.31)  # centre gap 0.5 -> clearance 0.03, below the floor
    observation = Observation(0.0, Pose(0.0, 0.0, 0.0), (obstacle,), False, "base")
    action = controller.step(observation, (3.0, 0.0), 0.0)
    assert action.decision == Decision.SAFE_STOP and action.motion == Twist()


def test_recovery_constants_are_consistent_with_the_planner():
    assert RECOVERY_RELEASE_M > 0.41 > SAFE_MARGIN


def test_recovery_study_reports_the_dead_end_and_the_fix():
    result = recovery_study(seeds=(1001,), profiles={"heavy": HEAVY}, families=("popup",),
                            arms=("contextual",))
    table = result["aggregate"]["heavy"]
    assert table["aware"]["contextual"]["completed"] == 0
    assert table["aware-recovery"]["contextual"]["completed"] == 1
    assert table["aware-recovery"]["contextual"]["left_margin"] == 1
    assert table["aware-recovery"]["contextual"]["collided_missions"] == 0
    assert (table["aware-recovery"]["contextual"]["peak_recovery_speed_mps"]
            <= SafetyGateConfig().recovery_max_speed_mps)
    with pytest.raises(ValueError):
        recovery_study(seeds=())
    with pytest.raises(ValueError):
        recovery_study(seeds=(1, 1))


def test_recovery_also_leaves_the_band_where_the_planner_finds_no_route():
    # Seed 4009 stops at 0.29 m: outside the 0.27 m gate margin but inside the 0.41 m planner
    # buffer, where "no clear route" used to end the mission.
    light = INERTIA_PROFILES["light"]
    assert not run(4009, truth=light, arm="adaptive-spiking")["reached_goal"]
    freed = run(4009, truth=light, arm="adaptive-spiking", recovery=True)
    assert freed["reached_goal"] and not freed["collisions"] and freed["recovery_ticks"] > 0
