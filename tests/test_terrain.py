"""Terrain surfaces, course, plant, estimator, ground sensor, policy and the generated world."""

import json
import math
import subprocess
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from neurosafe.embodied.world import Dynamics, Pose, Twist
from neurosafe.terrain import (
    ASPHALT,
    MUD,
    SLIPPERY,
    SURFACE_NAMES,
    SURFACES,
    WATER,
    Bump,
    GroundSensor,
    Pothole,
    TerrainBelief,
    TerrainCourse,
    TerrainEstimator,
    TerrainPlant,
    TerrainPolicy,
    Zone,
    classification_matrix,
    course_hazards,
    mixed_course,
    uniform_belief,
)
from neurosafe.terrain_study import (
    FREE_DISTANCE_M,
    accuracy_by_surface,
    detection_delays,
    drive_course,
    perturbed_surfaces,
    run_study,
    stopping_test,
)

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "ros2_ws" / "src" / "neurosafe_ros"
DT = 0.1


def certain(name):
    return TerrainBelief({n: float(n == name) for n in SURFACE_NAMES}, 99.0)


# ---- surfaces and course ---------------------------------------------------------------------


def test_surface_table_is_physically_ordered():
    assert SURFACES[ASPHALT].forward_gain == 1.0 and SURFACES[ASPHALT].brake_factor == 1.0
    for name in (MUD, SLIPPERY, WATER):
        assert SURFACES[name].forward_gain < 1.0
        assert SURFACES[name].brake_factor < 1.0
        assert SURFACES[name].speed_cap_mps is not None
    # The surface with the worst grip is the one that is given the largest extra margin.
    assert max(SURFACES.values(), key=lambda s: s.extra_margin_m).name == SLIPPERY


@pytest.mark.parametrize(
    "changes",
    [
        {"forward_gain": 0.0}, {"turn_gain": -1.0}, {"brake_factor": float("nan")},
        {"jitter": 0.9}, {"speed_cap_mps": 0.0}, {"extra_margin_m": -0.1},
        {"forward_gain": 2.0},
    ],
)
def test_surface_rejects_bad_values(changes):
    with pytest.raises(ValueError):
        replace(SURFACES[MUD], **changes)


def test_course_lookup_and_validation():
    course = mixed_course()
    assert course.surface_at(0.0) == ASPHALT
    assert course.surface_at(1.4) == MUD
    assert course.surface_at(2.0) == SLIPPERY
    assert course.surface_at(2.7) == WATER
    assert course.surface_at(10.0) == ASPHALT  # outside every zone: the default surface
    assert course.surface_at(1.0) == MUD and course.surface_at(1.8) == SLIPPERY  # [x0, x1)
    with pytest.raises(ValueError):
        course.surface_at(float("nan"))
    with pytest.raises(ValueError):
        TerrainCourse(zones=(Zone(MUD, 0, 2), Zone(WATER, 1.5, 3)))
    with pytest.raises(ValueError):
        Zone("lava", 0, 1)
    with pytest.raises(ValueError):
        Zone(MUD, 2, 1)
    with pytest.raises(ValueError):
        TerrainCourse(zones=(), default_surface="lava")
    with pytest.raises(ValueError):
        Pothole(1, 1, 0)
    with pytest.raises(ValueError):
        Bump(1, width=-1)


def test_features_are_found_under_the_chair():
    course = mixed_course()
    assert course.feature_at(3.45, 0.0) == "bump"
    assert course.feature_at(3.3, 0.0) is None
    assert course.feature_at(3.0, 0.0) == "pothole"
    assert course.feature_at(3.0, 0.2) == "pothole"
    assert course.feature_at(3.0, 0.4) is None
    assert course.feature_at(3.0, 0.9) is None


def test_bump_distance_counts_while_the_chair_is_still_on_the_bump():
    course = mixed_course()
    assert course.bump_distance(Pose(2.8, 0.0, 0.0), 0.9) == pytest.approx(0.65)
    assert course.bump_distance(Pose(2.0, 0.0, 0.0), 0.9) is None  # too far
    assert course.bump_distance(Pose(3.45, 0.0, 0.0), 0.9) == 0.0  # on it
    assert course.bump_distance(Pose(3.49, 0.0, 0.0), 0.9) == 0.0  # still on its far half
    assert course.bump_distance(Pose(3.7, 0.0, 0.0), 0.9) is None  # past it
    assert course.bump_distance(Pose(2.8, 0.0, math.pi), 0.9) is None  # driving away from it
    assert course.bump_distance(Pose(2.8, 0.0, math.pi / 2), 0.9) is None  # parallel to it
    assert course.bump_distance(Pose(2.8, 5.0, 0.0), 0.9) is None  # beside the bump's extent


def test_course_json_round_trip_and_committed_files_agree():
    course = mixed_course()
    assert TerrainCourse.from_dict(json.loads(json.dumps(course.to_dict()))) == course
    committed = TerrainCourse.load(PACKAGE / "config" / "terrain_course.json")
    assert committed == course


@pytest.mark.parametrize(
    "payload",
    [[], None, {"zones": [{"surface": "mud"}]}, {"zones": [{"surface": "mud", "x0": "a", "x1": 1}]},
     {"zones": [], "bumps": [{"x": 1, "nonsense": 2}]},
     {"zones": [], "potholes": [{"x": 1}]}, {"zones": [], "default_surface": "lava"}],
)
def test_malformed_course_files_are_rejected(payload):
    with pytest.raises((ValueError, TypeError)):
        TerrainCourse.from_dict(payload)


# ---- plant -------------------------------------------------------------------------------------


def run_plant(surface, command, seconds, seed=0):
    plant = TerrainPlant(0.5, seed)
    out = Twist()
    for _ in range(int(seconds / DT)):
        out = plant.step(surface, command, DT)
    return plant, out


def test_plant_applies_the_surface_gains():
    for name in SURFACE_NAMES:
        _, out = run_plant(name, Twist(0.3, 0.4), 3.0)
        s = SURFACES[name]
        assert out.forward == pytest.approx(0.3 * s.forward_gain, rel=0.4 * s.jitter + 0.05)
        assert out.turn == pytest.approx(0.4 * s.turn_gain)


def test_a_slippery_surface_keeps_rolling_after_the_command_drops():
    def stopping_distance_per_speed_squared(surface):
        plant, _ = run_plant(surface, Twist(0.3, 0.0), 3.0, seed=1)
        speed = plant.actual.forward
        distance = 0.0
        while plant.actual.forward > 0.005:
            distance += plant.step(surface, Twist(0.0, 0.0), DT).forward * DT
        return distance / speed**2  # = 1 / (2 * achieved deceleration)

    firm = stopping_distance_per_speed_squared(ASPHALT)
    assert stopping_distance_per_speed_squared(SLIPPERY) > 2.0 * firm
    assert stopping_distance_per_speed_squared(MUD) > 1.1 * firm
    assert stopping_distance_per_speed_squared(SLIPPERY) > stopping_distance_per_speed_squared(WATER)


def test_plant_is_reproducible_and_validates_input():
    a = [run_plant(MUD, Twist(0.3, 0.0), 2.0, seed=4)[1].forward for _ in range(2)]
    assert a[0] == a[1]
    plant = TerrainPlant()
    for bad in (Twist(float("nan"), 0.0), Twist(0.0, float("inf"))):
        with pytest.raises(ValueError):
            plant.step(ASPHALT, bad, DT)
    with pytest.raises(ValueError):
        plant.step("lava", Twist(), DT)
    with pytest.raises(ValueError):
        plant.step(ASPHALT, Twist(), 0.0)
    with pytest.raises(ValueError):
        TerrainPlant(brake_mps2=0.0)


# ---- estimator ---------------------------------------------------------------------------------


def settle(surface, seconds=4.0, weave=True, seed=0, estimator=None):
    plant = TerrainPlant(0.5, seed)
    estimator = estimator or TerrainEstimator(DT)
    dynamics = Dynamics(0.3, 0.5, 1.0)
    command = Twist()
    rng = np.random.default_rng(seed)
    for step in range(int(seconds / DT)):
        wanted = Twist(0.3, (0.3 if int(step * DT / 2) % 2 == 0 else -0.3) if weave else 0.0)
        command = dynamics.slew(command, wanted)
        actual = plant.step(surface, command, DT)
        measured = Twist(actual.forward + 0.01 * rng.standard_normal(),
                         actual.turn + 0.03 * rng.standard_normal())
        belief = estimator.update(command, measured)
    return belief


def test_estimator_starts_uncertain_and_is_uniform():
    estimator = TerrainEstimator(DT)
    belief = estimator.belief()
    assert belief.probabilities == pytest.approx(uniform_belief().probabilities)
    assert belief.evidence == 0.0
    assert sum(belief.probabilities.values()) == pytest.approx(1.0)


def test_estimator_names_each_surface_it_has_driven_on():
    wrong = []
    for name in SURFACE_NAMES:
        for seed in range(6):
            belief = settle(name, seed=seed)
            if belief.best != name:
                wrong.append((name, seed, belief.best))
            assert sum(belief.probabilities.values()) == pytest.approx(1.0)
    # Mud and water overlap in gain; allow a few cross-labels there but never an unsafe one.
    unsafe = [w for w in wrong if SURFACES[w[2]].speed_cap_mps is None
              or (SURFACES[w[0]].speed_cap_mps is not None
                  and SURFACES[w[2]].speed_cap_mps > SURFACES[w[0]].speed_cap_mps)]
    assert len(wrong) <= 6 and not unsafe, wrong


def test_estimator_is_not_fooled_by_a_stopped_chair():
    estimator = TerrainEstimator(DT)
    for _ in range(50):
        belief = estimator.update(Twist(0.0, 0.0), Twist(0.0, 0.0))
    assert belief.evidence < estimator.min_evidence
    assert belief.probabilities == pytest.approx(uniform_belief().probabilities)


def test_estimator_ignores_corrupt_samples():
    estimator = TerrainEstimator(DT)
    settle(MUD, estimator=estimator)
    before = estimator.belief().probabilities
    for bad in (Twist(float("nan"), 0.0), Twist(float("inf"), 1.0)):
        estimator.update(bad, Twist(0.1, 0.1))
        estimator.update(Twist(0.3, 0.1), bad)
    assert estimator.belief().probabilities == pytest.approx(before)


def test_estimator_adapts_when_the_ground_changes():
    estimator = TerrainEstimator(DT)
    assert settle(ASPHALT, estimator=estimator).best == ASPHALT
    assert settle(SLIPPERY, seconds=4.0, estimator=estimator).best == SLIPPERY


def test_estimator_input_validation():
    for kwargs in ({"dt": 0.0}, {"dt": 0.1, "window_s": 0.05}, {"min_evidence": 0.0},
                   {"sharpness": float("nan")}):
        with pytest.raises(ValueError):
            TerrainEstimator(**kwargs)


def test_random_motion_always_gives_a_valid_probability_vector():
    rng = np.random.default_rng(5)
    estimator = TerrainEstimator(DT)
    for _ in range(600):
        command = Twist(float(rng.uniform(-0.5, 0.5)), float(rng.uniform(-1, 1)))
        measured = Twist(float(rng.uniform(-0.6, 0.6)), float(rng.uniform(-1.2, 1.2)))
        belief = estimator.update(command, measured)
        values = list(belief.probabilities.values())
        assert all(math.isfinite(v) and 0.0 <= v <= 1.0 for v in values)
        assert sum(values) == pytest.approx(1.0)


# ---- ground sensor -------------------------------------------------------------------------


def test_ground_sensor_reports_potholes_in_range_and_view_only():
    course = mixed_course()
    sensor = GroundSensor(course, range_m=2.2, inflation_m=0.2)
    near = sensor.potholes_ahead(Pose(1.8, 0.0, 0.0))
    assert len(near) == 1
    assert near[0].x == 3.0 and near[0].y == 0.0 and near[0].radius == pytest.approx(0.25 + 0.2)
    assert sensor.potholes_ahead(Pose(0.0, 0.0, 0.0)) == ()  # too far
    assert sensor.potholes_ahead(Pose(1.8, 0.0, math.pi)) == ()  # looking away
    assert len(sensor.potholes_ahead(Pose(3.2, 0.0, math.pi))) == 1  # right next to it


def test_ground_sensor_misses_follow_the_miss_rate():
    course = mixed_course()
    pose = Pose(1.8, 0.0, 0.0)
    assert GroundSensor(course, miss_rate=1.0).potholes_ahead(pose) == ()
    sensor = GroundSensor(course, miss_rate=0.3, seed=2)
    seen = np.mean([len(sensor.potholes_ahead(pose)) for _ in range(2000)])
    assert seen == pytest.approx(0.7, abs=0.05)
    first = GroundSensor(course, miss_rate=0.3, seed=2)
    second = GroundSensor(course, miss_rate=0.3, seed=2)
    assert [len(first.potholes_ahead(pose)) for _ in range(50)] == [
        len(second.potholes_ahead(pose)) for _ in range(50)]
    with pytest.raises(ValueError):
        GroundSensor(course, miss_rate=1.5)
    with pytest.raises(ValueError):
        GroundSensor(course, range_m=0.0)


def test_planner_routes_around_a_pothole_on_the_centre_line():
    from neurosafe.embodied.controller import BUFFER_MARGIN, plan_route
    from neurosafe.embodied.world import Observation, segment_clearance

    course = mixed_course()
    pose = Pose(0.0, 0.0, 0.0)
    hole = course_hazards(course, inflation_m=0.0)
    assert plan_route(Observation(0.0, pose, ()), (4.8, 0.0)) == ((4.8, 0.0),)
    detour = plan_route(Observation(0.0, pose, hole), (4.8, 0.0))
    assert len(detour) >= 2 and detour[-1] == (4.8, 0.0)
    here = pose.point
    for waypoint in detour:  # every leg keeps the planner's buffer from the pothole
        assert segment_clearance(here, waypoint, hole) >= BUFFER_MARGIN
        here = waypoint


# ---- policy: one-sided ----------------------------------------------------------------------


def test_policy_caps_a_known_surface_and_leaves_asphalt_alone():
    policy = TerrainPolicy(brake_mps2=0.5, sight_m=1.2)
    assert policy.limits(certain(ASPHALT)).speed_cap_mps is None
    assert policy.limits(certain(ASPHALT)).extra_margin_m == 0.0
    for name in (MUD, SLIPPERY, WATER):
        limits = policy.limits(certain(name))
        assert limits.speed_cap_mps <= SURFACES[name].speed_cap_mps
        assert limits.extra_margin_m == SURFACES[name].extra_margin_m
    # Stopping-distance bound: the cap lets the chair stop inside the sight distance.
    for name in (MUD, SLIPPERY, WATER):
        cap = policy.surface_cap(name)
        s = SURFACES[name]
        stop = cap * cap / (2 * 0.5 * s.brake_factor)
        assert stop <= 1.2 - 0.10 - s.extra_margin_m + 1e-9 or cap == s.speed_cap_mps


def test_uncertainty_is_resolved_towards_the_more_careful_surface():
    policy = TerrainPolicy()
    unsure = uniform_belief()
    limits = policy.limits(unsure)
    assert limits.speed_cap_mps == pytest.approx(
        min(policy.surface_cap(n) for n in (MUD, SLIPPERY, WATER)))
    assert limits.extra_margin_m == max(SURFACES[n].extra_margin_m for n in SURFACE_NAMES)


def test_a_bump_ahead_only_lowers_the_cap():
    policy = TerrainPolicy()
    for belief in (certain(ASPHALT), certain(MUD), certain(SLIPPERY)):
        base = policy.limits(belief)
        with_bump = policy.limits(belief, bump_distance_m=0.4)
        assert with_bump.speed_cap_mps is not None
        assert base.speed_cap_mps is None or with_bump.speed_cap_mps <= base.speed_cap_mps
        assert with_bump.extra_margin_m == base.extra_margin_m


def test_policy_is_one_sided_for_random_beliefs():
    rng = np.random.default_rng(1)
    policy = TerrainPolicy()
    caps = {n: policy.surface_cap(n) for n in SURFACE_NAMES}
    for _ in range(500):
        weights = rng.dirichlet(np.ones(len(SURFACE_NAMES)) * rng.uniform(0.2, 2))
        belief = TerrainBelief(dict(zip(SURFACE_NAMES, map(float, weights), strict=True)), 9.0)
        bump = None if rng.random() < 0.5 else float(rng.uniform(0, 0.9))
        limits = policy.limits(belief, bump)
        plausible = [n for n, p in belief.probabilities.items() if p >= policy.plausible]
        # never faster than any plausible surface allows, never less margin than any needs
        for name in plausible:
            if caps[name] is not None and limits.speed_cap_mps is not None:
                assert limits.speed_cap_mps <= caps[name] + 1e-12
            elif caps[name] is not None:
                raise AssertionError("a plausible capped surface left the speed uncapped")
            assert limits.extra_margin_m >= SURFACES[name].extra_margin_m
        if bump is not None:
            assert limits.speed_cap_mps <= policy.bump_speed_mps


@pytest.mark.parametrize(
    "kwargs",
    [{"brake_mps2": 0.0}, {"sight_m": -1.0}, {"stop_margin_m": -0.1}, {"plausible": 0.0},
     {"bump_speed_mps": float("nan")}],
)
def test_policy_rejects_bad_settings(kwargs):
    with pytest.raises(ValueError):
        TerrainPolicy(**kwargs)


def test_classification_matrix_counts():
    matrix = classification_matrix([MUD, MUD, WATER], [MUD, WATER, WATER])
    assert matrix[MUD][MUD] == 1 and matrix[MUD][WATER] == 1 and matrix[WATER][WATER] == 1
    with pytest.raises(ValueError):
        classification_matrix([MUD], [MUD, MUD])


# ---- study -----------------------------------------------------------------------------------


def test_study_runs_are_deterministic_and_reach_the_goal():
    course = mixed_course()
    a = drive_course(course, "estimated", 7)
    b = drive_course(course, "estimated", 7)
    assert a.guess == b.guess and a.duration_s == b.duration_s
    assert a.reached and a.bump_speed is not None
    assert perturbed_surfaces(7) == perturbed_surfaces(7) != perturbed_surfaces(8)


def test_terrain_awareness_removes_the_slippery_overshoot_and_costs_time():
    blind = [stopping_test(SLIPPERY, "blind", s) for s in range(10)]
    aware = [stopping_test(SLIPPERY, "estimated", s) for s in range(10)]
    assert np.mean([r["stop_distance_m"] for r in blind]) > FREE_DISTANCE_M
    assert max(r["stop_distance_m"] for r in aware) < FREE_DISTANCE_M
    course = mixed_course()
    assert drive_course(course, "estimated", 1).duration_s > drive_course(
        course, "blind", 1).duration_s


def test_study_summary_has_the_documented_shape():
    results = run_study(seeds=(1, 2))
    assert set(results) >= {"assumptions", "estimator_with_weave", "estimator_straight_only",
                            "detection_delay_with_weave", "crossing", "stopping"}
    assert set(results["crossing"]) == {"blind", "estimated", "oracle"}
    assert results["crossing"]["estimated"]["bump_speed_mean_mps"] < 0.2 < \
        results["crossing"]["blind"]["bump_speed_mean_mps"]
    runs = [drive_course(mixed_course(), "estimated", s) for s in (1, 2)]
    assert accuracy_by_surface(runs)["overall"]["accuracy"] > 0.7
    assert set(detection_delays(runs)) == set(SURFACE_NAMES)


# ---- generated Gazebo world ---------------------------------------------------------------------


def test_committed_terrain_world_matches_its_generator():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "make_terrain_world.py"), "--check"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_terrain_world_has_the_course_the_json_describes():
    root = ET.parse(PACKAGE / "worlds" / "neurosafe_terrain_world.sdf").getroot()
    names = {model.get("name") for model in root.iter("model")}
    course = mixed_course()
    for index, zone in enumerate(course.zones):
        assert f"terrain_{zone.surface}_{index}" in names
    assert "terrain_bump_0" in names and "terrain_pothole_0" in names
    assert "adaptive_gain_zone_visual" not in names  # the old orange patch would mislead
    assert "rear_stop_post" in names
    bump = next(m for m in root.iter("model") if m.get("name") == "terrain_bump_0")
    assert bump.find(".//collision") is not None  # the bump is physical
    hole = next(m for m in root.iter("model") if m.get("name") == "terrain_pothole_0")
    assert hole.find(".//collision") is None  # depth is not modelled: the sensor reports it


@pytest.mark.parametrize("world", ["neurosafe_world.sdf", "neurosafe_terrain_world.sdf"])
def test_both_worlds_carry_a_rear_lidar_on_its_own_topic(world):
    root = ET.parse(PACKAGE / "worlds" / world).getroot()
    sensors = {s.get("name"): s for s in root.iter("sensor")}
    assert {"front_lidar", "rear_lidar"} <= set(sensors)
    assert sensors["rear_lidar"].findtext("topic") == "/scan_rear"
    assert sensors["front_lidar"].findtext("topic") == "/scan"
    yaw = float(sensors["rear_lidar"].findtext("pose").split()[-1])
    assert yaw == pytest.approx(math.pi, abs=1e-3)  # faces backwards


def test_launch_file_bridges_the_rear_scan_and_exposes_the_new_arguments():
    text = (PACKAGE / "launch" / "neurosafe_gazebo.launch.py").read_text()
    for needle in ("/scan_rear@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan", "world_file",
                   "terrain_course_path", "terrain_aware", "fusion_enabled", "fusion_channels",
                   "channel_hub", "hub_intent_script"):
        assert needle in text, needle
    setup = (PACKAGE / "setup.py").read_text()
    assert "channel_hub = neurosafe_ros.channel_hub_node:main" in setup
    assert 'glob("config/*.json")' in setup


def test_bump_is_a_rounded_ridge_not_a_square_step():
    root = ET.parse(PACKAGE / "worlds" / "neurosafe_terrain_world.sdf").getroot()
    bump = next(m for m in root.iter("model") if m.get("name") == "terrain_bump_0")
    assert bump.find(".//collision/geometry/cylinder") is not None
    assert bump.find(".//collision/geometry/box") is None
    # the ridge peaks at the course's bump height: pose z + radius == height
    z = float(bump.find("pose").text.split()[2]) if bump.find("pose") is not None else \
        float(bump.find("static/..").findtext("pose").split()[2])
    radius = float(bump.find(".//collision//radius").text)
    assert z + radius == pytest.approx(mixed_course().bumps[0].height, abs=1e-3)


def test_standalone_gate_node_uses_the_rear_scan_and_ignores_stale_scans():
    source = (PACKAGE / "neurosafe_ros" / "safety_gate_node.py").read_text(encoding="utf-8")
    assert '"/scan_rear"' in source
    assert "rear_obstacle_distance_m" in source
    assert "SCAN_STALE_S" in source


# ---- hazard memory ------------------------------------------------------------------------------


def test_hazard_memory_keeps_a_seen_pothole_when_it_leaves_the_sensor_cone():
    from neurosafe.terrain import HazardMemory

    course = mixed_course()
    sensor = GroundSensor(course)
    memory = HazardMemory(keep_range_m=4.0)
    facing = Pose(1.5, 0.0, 0.0)
    away = Pose(1.5, 0.0, math.pi)
    assert len(memory.update(facing, sensor.potholes_ahead(facing))) == 1
    assert sensor.potholes_ahead(away) == ()
    assert len(memory.update(away, sensor.potholes_ahead(away))) == 1  # remembered
    assert memory.update(Pose(-5.0, 0.0, 0.0), ()) == ()  # too far away to matter
    again = memory.update(facing, sensor.potholes_ahead(facing))
    assert len(again) == 1  # the same hole is not counted twice
    memory.clear()
    assert memory.update(away, ()) == ()


def test_hazard_memory_rejects_a_bad_range():
    from neurosafe.terrain import HazardMemory

    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            HazardMemory(bad)


# ---- committed Gazebo runs ------------------------------------------------------------------------


def _summaries():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from summarize_terrain_run import summarize
    finally:
        sys.path.pop(0)
    import json

    folder = ROOT / "reports" / "terrain_study"
    return {name: summarize(json.loads((folder / f"gazebo_{name}_run.json").read_text()))
            for name in ("aware", "blind")}


def test_committed_gazebo_runs_show_the_aware_chair_avoiding_the_pothole_and_slowing_down():
    runs = _summaries()
    assert runs["aware"]["entered_pothole"] is False and runs["blind"]["entered_pothole"] is True
    assert runs["aware"]["bump_speed_mps"] < 0.2 < runs["blind"]["bump_speed_mps"]
    for surface in ("mud", "slippery"):
        assert (runs["aware"]["mean_speed_mps_by_surface"][surface]
                < runs["blind"]["mean_speed_mps_by_surface"][surface])
    assert runs["aware"]["time_to_goal_s"] > runs["blind"]["time_to_goal_s"]  # the price of care
