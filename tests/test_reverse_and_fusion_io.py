"""BACK end to end in the controller, rear-lidar geometry, and the multichannel message format."""

import math
import time
from dataclasses import replace

import numpy as np
import pytest

from neurosafe.channels import EEG, THROAT, VOICE, ChannelPolicy
from neurosafe.embodied.checkpoint import build_motor_controller
from neurosafe.embodied.controller import REVERSE_MPS, MotorController
from neurosafe.embodied.world import Observation, Pose, Twist
from neurosafe.guard import GuardedGate
from neurosafe.models import Command, Decision, Prediction, RobotContext
from neurosafe.robot_simulator import CircleObstacle
from neurosafe.ros_adapter import (
    LidarFrame,
    body_velocity_from_poses,
    controller_speed_scale,
    merge_obstacles,
    parse_channel_readings,
    parse_intent_script,
    project_lidar_obstacles,
)
from neurosafe.safety_gate import SafetyGate, SafetyGateConfig
from neurosafe.spiking_brain import StreamingBrain
from neurosafe.wheelchair import get_profile

NOW = 1000.0


def observation(obstacles=(), x=2.0, heading=0.0, t=NOW):
    return Observation(timestamp=t, pose=Pose(x, 0.0, heading), obstacles=tuple(obstacles))


def reverse_step(controller, obstacles, scale=1.0, t=NOW):
    return controller.step(observation(obstacles, t=t), (4.8, 0.0), t, intent=Command.BACK,
                           input_speed_scale=scale)


# ---- controller: reverse -------------------------------------------------------------------


def test_back_with_clear_space_moves_backwards_at_reverse_speed():
    controller = MotorController("adaptive-spiking")
    action = reverse_step(controller, ())
    assert action.skill == "reverse"
    assert action.decision == Decision.EXECUTE
    assert action.motion.forward == pytest.approx(-REVERSE_MPS)
    assert action.motion.turn == 0.0


def test_back_is_refused_when_something_is_right_behind():
    controller = MotorController("adaptive-spiking")
    action = reverse_step(controller, [CircleObstacle(1.7, 0.0, 0.1)])  # 0.3 m behind the origin
    assert action.motion == Twist()
    assert "no clear space behind" in action.reason


def test_an_obstacle_in_front_does_not_block_reversing():
    controller = MotorController("adaptive-spiking")
    action = reverse_step(controller, [CircleObstacle(2.4, 0.0, 0.1)])
    assert action.skill == "reverse" and action.motion.forward < 0


def test_reverse_works_when_boxed_in_front_where_the_planner_has_no_route():
    controller = MotorController("adaptive-spiking")
    wall = [CircleObstacle(2.4, y / 10, 0.1) for y in range(-12, 13)]
    forward = controller.step(observation(wall), (4.8, 0.0), NOW, intent=Command.FORWARD)
    assert forward.motion == Twist()  # blocked ahead
    back = MotorController("adaptive-spiking").step(
        observation(wall), (4.8, 0.0), NOW, intent=Command.BACK)
    assert back.skill == "reverse" and back.motion.forward < 0


def test_the_planner_never_reverses_without_a_back_intent():
    controller = MotorController("adaptive-spiking")
    for intent in (None, Command.FORWARD, Command.LEFT, Command.RIGHT, Command.STOP):
        action = controller.step(observation(), (4.8, 0.0), NOW, intent=intent)
        assert action.motion.forward >= 0, intent


def test_input_speed_scale_scales_the_reverse_motion():
    controller = MotorController("adaptive-spiking")
    action = reverse_step(controller, (), scale=0.5)
    assert action.motion.forward == pytest.approx(-0.5 * REVERSE_MPS)


def test_wheelchair_reverses_slower_than_it_drives():
    profile = get_profile("wheelchair")
    controller, _ = build_motor_controller("adaptive", profile=profile)
    assert controller.reverse_mps == profile.reverse_mps < profile.cruise_mps
    action = reverse_step(controller, ())
    assert abs(action.motion.forward) <= profile.reverse_mps + 1e-9


def test_reverse_speed_limits_are_validated():
    with pytest.raises(ValueError):
        MotorController("adaptive-spiking", reverse_mps=0.0)
    with pytest.raises(ValueError):
        MotorController("adaptive-spiking", reverse_mps=float("nan"))
    with pytest.raises(ValueError):
        MotorController("adaptive-spiking", cruise_mps=0.3, reverse_mps=0.4)
    with pytest.raises(ValueError):
        replace(get_profile("wheelchair"), reverse_mps=1.0)


def test_reverse_is_never_faster_than_the_limit_under_random_inputs():
    rng = np.random.default_rng(3)
    for trial in range(60):
        controller = MotorController("adaptive-spiking")
        obstacles = [CircleObstacle(float(rng.uniform(0, 4)), float(rng.uniform(-1, 1)), 0.1)
                     for _ in range(int(rng.integers(0, 6)))]
        scale = float(rng.uniform(0, 1))
        action = reverse_step(controller, obstacles, scale=scale, t=NOW + trial)
        assert action.motion.forward <= 0.0
        assert action.motion.forward >= -REVERSE_MPS - 1e-9
        assert action.motion.turn == 0.0


def test_terrain_limits_only_lower_the_forward_command():
    controller = MotorController("adaptive-spiking")
    free = controller.step(observation(), (4.8, 0.0), NOW, intent=Command.FORWARD)
    capped = MotorController("adaptive-spiking")
    capped.set_terrain_limits(0.10, 0.2)
    slow = capped.step(observation(), (4.8, 0.0), NOW, intent=Command.FORWARD)
    assert 0 < slow.motion.forward <= 0.10 + 1e-9 < free.motion.forward
    capped.set_terrain_limits(None, 0.0)
    assert capped.terrain_cap_mps is None
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            capped.set_terrain_limits(bad, 0.0)
    with pytest.raises(ValueError):
        capped.set_terrain_limits(0.2, -0.1)


# ---- rear lidar geometry -------------------------------------------------------------------


def frame(ranges, angle_min=-math.pi / 2, increment=math.pi / 180):
    return LidarFrame(tuple(ranges), angle_min, increment, 0.08, 8.0, min(ranges), len(ranges),
                      len(ranges))


def test_rear_sensor_points_land_behind_the_chair():
    ahead = [8.0] * 181
    ahead[90] = 1.0  # straight along the sensor axis
    pose = Pose(5.0, 2.0, 0.0)
    rear = project_lidar_obstacles(frame(ahead), pose, sensor_offset_m=0.285,
                                   sensor_yaw_rad=math.pi, maximum_distance_m=3.0)
    assert len(rear) == 1
    assert rear[0].x == pytest.approx(5.0 - 0.285 - 1.0, abs=0.03)
    assert rear[0].y == pytest.approx(2.0, abs=0.03)


def test_rear_sensor_follows_the_heading():
    ranges = [8.0] * 181
    ranges[90] = 1.0
    pose = Pose(0.0, 0.0, math.pi / 2)  # facing +y, so "behind" is -y
    (point,) = project_lidar_obstacles(frame(ranges), pose, sensor_offset_m=0.285,
                                       sensor_yaw_rad=math.pi)
    assert point.y == pytest.approx(-1.285, abs=0.03) and point.x == pytest.approx(0.0, abs=0.03)


def test_front_projection_is_unchanged_by_the_new_yaw_argument():
    ranges = [8.0] * 181
    ranges[90] = 1.0
    pose = Pose(1.0, 0.0, 0.0)
    old = project_lidar_obstacles(frame(ranges), pose)
    new = project_lidar_obstacles(frame(ranges), pose, sensor_yaw_rad=0.0)
    assert old == new and old[0].x == pytest.approx(2.28, abs=0.03)
    with pytest.raises(ValueError):
        project_lidar_obstacles(frame(ranges), pose, sensor_yaw_rad=float("nan"))


def test_merge_obstacles_deduplicates_and_keeps_the_larger_radius():
    a = (CircleObstacle(1.0, 1.0, 0.1), CircleObstacle(2.0, 2.0, 0.1))
    b = (CircleObstacle(1.01, 1.0, 0.3), CircleObstacle(3.0, 3.0, 0.1))
    merged = merge_obstacles(a, b)
    assert len(merged) == 3
    assert max(item.radius for item in merged if abs(item.x - 1.0) < 0.1) == 0.3
    assert merge_obstacles() == ()


# ---- gate scale for BACK, odometry velocity, intent script ---------------------------------


def clear_context(**extra):
    return RobotContext(obstacle_distance_m=3.0, rear_obstacle_distance_m=2.0, now=NOW, **extra)


def test_controller_scale_is_not_double_capped_for_back():
    gate = SafetyGate(SafetyGateConfig())
    result = gate.evaluate(Prediction(Command.BACK, {Command.BACK: 0.95, Command.STOP: 0.05},
                                      NOW), clear_context())
    assert result.decision == Decision.EXECUTE
    assert result.speed_scale == pytest.approx(0.40)  # gate: 40% of normal speed
    assert controller_speed_scale(result, 0.35) == 1.0  # the controller already reverses slowly
    forward = gate.evaluate(Prediction(Command.FORWARD, {Command.FORWARD: 0.95,
                                                         Command.STOP: 0.05}, NOW), clear_context())
    assert controller_speed_scale(forward, 0.35) == forward.speed_scale


def test_controller_scale_is_zero_for_a_refused_or_restricted_back():
    gate = SafetyGate(SafetyGateConfig())
    refused = gate.evaluate(Prediction(Command.BACK, {Command.BACK: 0.95, Command.STOP: 0.05},
                                       NOW), RobotContext(obstacle_distance_m=3.0, now=NOW))
    assert refused.decision == Decision.SAFE_STOP
    assert controller_speed_scale(refused, 0.35) == 0.0
    restricted = gate.evaluate(Prediction(Command.BACK, {Command.BACK: 0.70, Command.STOP: 0.30},
                                          NOW), clear_context())
    assert restricted.decision == Decision.RESTRICT
    assert controller_speed_scale(restricted, 0.35) == pytest.approx(0.35)


def test_body_velocity_from_poses():
    before, after = Pose(0.0, 0.0, 0.0), Pose(0.05, 0.0, 0.02)
    twist = body_velocity_from_poses(before, after, 0.1)
    assert twist.forward == pytest.approx(0.5) and twist.turn == pytest.approx(0.2)
    back = body_velocity_from_poses(after, before, 0.1)
    assert back.forward < 0 and back.turn < 0
    wrapped = body_velocity_from_poses(Pose(0, 0, math.pi - 0.01), Pose(0, 0, -math.pi + 0.01), 0.1)
    assert wrapped.turn == pytest.approx(0.2)
    for dt in (0.0, 0.01, 0.6, float("nan"), -0.1):
        assert body_velocity_from_poses(before, after, dt) is None
    assert body_velocity_from_poses(Pose(float("nan"), 0, 0), after, 0.1) is None


def test_intent_script_parsing():
    script = parse_intent_script("0-8:FORWARD, 8-12:back,15-20:LEFT")
    assert script == [(0.0, 8.0, Command.FORWARD), (8.0, 12.0, Command.BACK),
                      (15.0, 20.0, Command.LEFT)]
    assert parse_intent_script("") == []
    for bad in ("0-8", "8-0:FORWARD", "0-8:SIDEWAYS", "a-b:LEFT", "0-5:LEFT,3-9:RIGHT",
                "-1-5:LEFT", "0-nan:LEFT", "5:LEFT"):
        with pytest.raises(ValueError):
            parse_intent_script(bad)


# ---- multichannel message --------------------------------------------------------------------


def reading(**probabilities):
    rest = 1.0 - sum(probabilities.values())
    return {"STOP": rest, **probabilities}


def message(channels, created_at=None):
    return {"created_at": time.time() if created_at is None else created_at,
            "channels": channels}


def test_a_valid_message_is_parsed():
    payload = message({"eeg": reading(FORWARD=0.8), "voice": reading(BACK=0.9)})
    readings, rejected, created = parse_channel_readings(payload, now=time.time())
    assert set(readings) == {"eeg", "voice"} and rejected == ()
    assert readings["voice"][Command.BACK] == pytest.approx(0.9)
    assert created > 0


def test_one_broken_channel_does_not_silence_the_others():
    payload = message({
        "eeg": reading(LEFT=0.7),
        "voice": {"LEFT": float("nan"), "STOP": 1.0},
        "throat": {"LEFT": 0.5, "STOP": 0.2},  # does not sum to 1
        "radar": reading(LEFT=0.5),  # unknown channel
    })
    readings, rejected, _ = parse_channel_readings(payload, now=time.time())
    assert set(readings) == {"eeg"}
    assert set(rejected) == {"voice", "throat", "radar"}


@pytest.mark.parametrize(
    "bad",
    [
        {"LEFT": True, "STOP": 0.0},
        {"LEFT": -0.1, "STOP": 1.1},
        {"LEFT": 1.5, "STOP": -0.5},
        {"JUMP": 1.0},
        {},
        [],
        None,
        "LEFT",
    ],
)
def test_malformed_channel_readings_are_rejected(bad):
    _, rejected, _ = parse_channel_readings(message({"eeg": bad}), now=time.time())
    assert rejected == ("eeg",)


@pytest.mark.parametrize(
    "payload",
    [
        [], "text", None, 3,
        {"channels": {}},
        {"created_at": 1.0},
        {"created_at": "soon", "channels": {}},
        {"created_at": float("nan"), "channels": {}},
        {"created_at": 1.0, "channels": []},
    ],
)
def test_malformed_messages_raise(payload):
    with pytest.raises((TypeError, ValueError)):
        parse_channel_readings(payload, now=time.time())


def test_a_message_from_the_future_is_refused():
    with pytest.raises(ValueError):
        parse_channel_readings(message({}, created_at=time.time() + 5), now=time.time())


def test_parser_survives_random_garbage():
    rng = np.random.default_rng(11)
    values = [None, True, 0, 1.0, float("nan"), float("inf"), "x", [], {}, {"STOP": 1.0},
              {"LEFT": 0.5, "STOP": 0.5}, [1, 2]]
    for _ in range(500):
        payload = {
            "created_at": values[int(rng.integers(len(values)))],
            "channels": {name: values[int(rng.integers(len(values)))]
                         for name in ("eeg", "voice", "throat") if rng.random() < 0.7},
        }
        if rng.random() < 0.2:
            payload.pop("channels")
        try:
            readings, rejected, _ = parse_channel_readings(payload, now=time.time())
        except (TypeError, ValueError):
            continue
        for probabilities in readings.values():
            assert abs(sum(probabilities.values()) - 1.0) <= 0.02
            assert all(0.0 <= v <= 1.0 for v in probabilities.values())
        assert not set(readings) & set(rejected)


# ---- gate with channel-dependent thresholds ----------------------------------------------------


def test_thresholds_follow_the_channels_that_were_heard():
    config = SafetyGateConfig()
    policy = ChannelPolicy()
    eeg_exec, _ = policy.thresholds(frozenset({EEG}))
    two_exec, _ = policy.thresholds(frozenset({EEG, VOICE}))
    assert two_exec < eeg_exec
    guarded = GuardedGate.from_options(config, channel_policy=True)
    confidence = (eeg_exec + two_exec) / 2  # between the two thresholds
    prediction = Prediction(Command.FORWARD,
                            {Command.FORWARD: confidence, Command.STOP: 1 - confidence}, NOW)
    context = RobotContext(obstacle_distance_m=3.0, now=NOW)
    alone = guarded.evaluate(prediction, context, (EEG,))
    agreed = guarded.evaluate(prediction, context, (EEG, VOICE))
    assert alone.decision != Decision.EXECUTE
    assert agreed.decision == Decision.EXECUTE


def test_without_a_channel_policy_sources_are_ignored():
    guarded = GuardedGate.from_options(SafetyGateConfig())
    plain = SafetyGate(SafetyGateConfig())
    prediction = Prediction(Command.FORWARD, {Command.FORWARD: 0.7, Command.STOP: 0.3}, NOW)
    context = RobotContext(obstacle_distance_m=3.0, now=NOW)
    assert guarded.evaluate(prediction, context, (EEG, VOICE, THROAT)) == plain.evaluate(
        prediction, context)


def test_physical_checks_do_not_depend_on_the_channels():
    guarded = GuardedGate.from_options(SafetyGateConfig(), channel_policy=True)
    prediction = Prediction(Command.FORWARD, {Command.FORWARD: 0.99, Command.STOP: 0.01}, NOW)
    near = RobotContext(obstacle_distance_m=0.1, now=NOW)
    for sources in ((EEG,), (VOICE,), (EEG, VOICE, THROAT)):
        assert guarded.evaluate(prediction, near, sources).decision == Decision.SAFE_STOP
    back = Prediction(Command.BACK, {Command.BACK: 0.99, Command.STOP: 0.01}, NOW)
    for sources in ((EEG,), (VOICE,), (EEG, VOICE, THROAT)):
        result = guarded.evaluate(back, RobotContext(obstacle_distance_m=3.0, now=NOW), sources)
        assert result.decision == Decision.SAFE_STOP  # rear distance unknown: refused


def test_streaming_brain_reports_which_channels_it_heard():
    from neurosafe.fusion_study import COMMANDS

    brain = StreamingBrain((EEG, VOICE, THROAT), seed=1)
    strong = {c: (0.9 if c == Command.FORWARD else 0.025) for c in COMMANDS}
    decision = None
    for _ in range(4):
        decision = brain.push({EEG: strong, VOICE: strong}, NOW)
        if decision is not None:
            break
    assert decision is not None and decision.command == Command.FORWARD
    assert brain.last_sources == frozenset({EEG, VOICE})
    assert brain.last_agreeing_sources == frozenset({EEG, VOICE})


def test_streaming_brain_does_not_count_a_disagreeing_channel_as_agreement():
    from neurosafe.fusion_study import COMMANDS
    from neurosafe.spiking_brain import BrainConfig

    brain = StreamingBrain(
        (EEG, VOICE),
        config=BrainConfig(decision_rate_hz=1.0, decision_margin_hz=0.0),
        seed=4,
    )
    def strong(command):
        return {c: (0.96 if c == command else 0.01) for c in COMMANDS}

    decision = None
    for _ in range(5):
        decision = brain.push(
            {EEG: strong(Command.FORWARD), VOICE: strong(Command.BACK)}, NOW
        )
        if decision is not None:
            break
    assert decision is not None
    assert brain.last_sources == frozenset({EEG, VOICE})
    assert len(brain.last_agreeing_sources) <= 1


# ---- steering_intent -------------------------------------------------------------------------


def test_steering_intent_is_forward_when_on_course_else_toward_the_waypoint():
    from neurosafe.ros_adapter import steering_intent

    goal = (4.0, 0.0)
    assert steering_intent(Pose(0.0, 0.0, 0.0), (), goal) == Command.FORWARD
    assert steering_intent(Pose(0.0, 0.0, 0.15), (), goal) == Command.FORWARD  # inside tolerance
    assert steering_intent(Pose(0.0, 0.0, 0.5), (), goal) == Command.RIGHT  # goal is to the right
    assert steering_intent(Pose(0.0, 0.0, -0.5), (), goal) == Command.LEFT
    # the next waypoint wins over the goal
    assert steering_intent(Pose(0.0, 0.0, 0.0), ((1.0, 1.0),), goal) == Command.LEFT
    with pytest.raises(ValueError):
        steering_intent(Pose(0.0, 0.0, 0.0), (), goal, straight_tolerance_rad=-1.0)
    with pytest.raises(ValueError):
        steering_intent(Pose(0.0, 0.0, 0.0), (), goal, straight_tolerance_rad=float("nan"))
