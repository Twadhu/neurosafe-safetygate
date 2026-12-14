import csv
from math import cos, pi, sin

import pytest

from neurosafe.embodied.world import Pose
from neurosafe.models import Command
from neurosafe.ros_adapter import (
    GuidedReplay,
    actuation_gain_region,
    build_eeg_prediction_payload,
    command_to_velocity,
    lidar_point_inflation_for_footprint,
    load_replay_rows,
    parse_eeg_prediction_payload,
    parse_lidar_frame,
    pose_from_quaternion,
    project_lidar_obstacles,
    shared_control_velocity,
)


@pytest.mark.parametrize(
    ("command", "linear", "angular"),
    [
        (Command.STOP, 0.0, 0.0),
        (Command.FORWARD, 0.25, 0.0),
        (Command.LEFT, 0.0, 0.6),
        (Command.RIGHT, 0.0, -0.6),
    ],
)
def test_command_to_velocity(command, linear, angular):
    velocity = command_to_velocity(command, 0.5)
    assert velocity.linear_x == pytest.approx(linear)
    assert velocity.angular_z == pytest.approx(angular)


def test_speed_scale_is_bounded():
    assert command_to_velocity(Command.FORWARD, 3.0).linear_x == 0.5
    assert command_to_velocity(Command.FORWARD, -1.0).linear_x == 0.0


def test_replay_rows_can_select_a_held_out_subject(tmp_path):
    path = tmp_path / "predictions.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["held_out_subject", "prediction"])
        writer.writeheader()
        writer.writerows(
            [
                {"held_out_subject": "1", "prediction": "LEFT"},
                {"held_out_subject": "2", "prediction": "RIGHT"},
            ]
        )
    assert load_replay_rows(path, 2)[0]["prediction"] == "RIGHT"


def test_replay_rows_can_select_a_participant_from_the_three_class_lab_export(tmp_path):
    path = tmp_path / "recorded_eeg.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["participant", "true_cue"])
        writer.writeheader()
        writer.writerows(
            [
                {"participant": "1", "true_cue": "REST"},
                {"participant": "2", "true_cue": "LEFT_FIST"},
            ]
        )
    assert load_replay_rows(path, 2)[0]["true_cue"] == "LEFT_FIST"


def test_replay_rows_rejects_empty_selection(tmp_path):
    path = tmp_path / "predictions.csv"
    path.write_text("held_out_subject,prediction\n1,LEFT\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_replay_rows(path, 9)


def test_replay_rows_requires_a_participant_column_when_filtering(tmp_path):
    path = tmp_path / "predictions.csv"
    path.write_text("prediction\nLEFT\n", encoding="utf-8")
    with pytest.raises(ValueError, match="participant or held_out_subject"):
        load_replay_rows(path, 1)


def test_three_class_eeg_payload_preserves_rest_and_selects_hold():
    payload = build_eeg_prediction_payload(
        {
            "participant": "7",
            "run": "8",
            "start_sample": "1600",
            "true_cue": "REST",
            "rest_probability": "0.82",
            "left_probability": "0.10",
            "right_probability": "0.08",
            "safety_output": "LEFT",
        },
        created_at=123.5,
    )
    assert payload["command"] == "STOP"
    assert payload["participant"] == 7
    assert payload["trial"] == 1600
    assert payload["run"] == 8
    assert payload["truth"] == "REST"
    assert payload["probabilities"] == {
        "STOP": 0.82,
        "LEFT": 0.10,
        "RIGHT": 0.08,
    }
    assert payload["created_at"] == 123.5


def test_three_class_eeg_payload_selects_the_highest_motion_probability():
    payload = build_eeg_prediction_payload(
        {
            "participant": "2",
            "true_cue": "RIGHT_FIST",
            "rest_probability": "0.05",
            "left_probability": "0.10",
            "right_probability": "0.85",
        },
        created_at=12.0,
    )
    assert payload["command"] == "RIGHT"
    assert set(payload["probabilities"]) == {"STOP", "LEFT", "RIGHT"}


def test_legacy_two_class_eeg_payload_remains_supported():
    payload = build_eeg_prediction_payload(
        {
            "held_out_subject": "3",
            "truth": "LEFT",
            "left_probability": "0.7",
            "right_probability": "0.3",
        },
        created_at=10.0,
    )
    assert payload["command"] == "LEFT"
    assert payload["probabilities"] == {"LEFT": 0.7, "RIGHT": 0.3}
    assert payload["participant"] == 3


@pytest.mark.parametrize(
    ("row", "message"),
    [
        (
            {"left_probability": "0.7", "right_probability": "0.2"},
            "must sum to 1",
        ),
        (
            {"left_probability": "nan", "right_probability": "0.0"},
            "finite values",
        ),
        (
            {"left_probability": "1.2", "right_probability": "-0.2"},
            "finite values",
        ),
        (
            {"left_probability": "1.0"},
            "missing a valid class probability",
        ),
    ],
)
def test_eeg_payload_rejects_invalid_probabilities(row, message):
    with pytest.raises(ValueError, match=message):
        build_eeg_prediction_payload(row, created_at=1.0)


def test_eeg_payload_rejects_invalid_timestamp_and_metadata():
    row = {
        "participant": "not-an-id",
        "rest_probability": "0.1",
        "left_probability": "0.8",
        "right_probability": "0.1",
    }
    with pytest.raises(ValueError, match="finite timestamp"):
        build_eeg_prediction_payload(row, created_at=float("nan"))
    with pytest.raises(ValueError, match="participant must be an integer"):
        build_eeg_prediction_payload(row, created_at=1.0)


def test_shared_control_combines_steering_and_safe_forward_motion():
    velocity = shared_control_velocity(Command.LEFT, 1.0, obstacle_distance_m=2.0)
    assert velocity.linear_x == pytest.approx(0.225)
    assert velocity.angular_z == pytest.approx(1.2)


@pytest.mark.parametrize("distance", [None, 0.2])
def test_shared_control_fails_closed_without_clear_lidar(distance):
    assert shared_control_velocity(Command.RIGHT, 1.0, distance) == command_to_velocity(
        Command.STOP, 0.0
    )


def test_pose_from_quaternion_normalises_and_validates_odometry():
    pose = pose_from_quaternion(1.0, 2.0, 0.0, 0.0, 2 * sin(pi / 4), 2 * cos(pi / 4))
    assert pose.x == pytest.approx(1.0)
    assert pose.y == pytest.approx(2.0)
    assert pose.heading == pytest.approx(pi / 2)
    with pytest.raises(ValueError, match="non-zero norm"):
        pose_from_quaternion(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        pose_from_quaternion(float("nan"), 0.0, 0.0, 0.0, 0.0, 1.0)


def test_lidar_parser_treats_positive_infinity_as_clear_space():
    frame = parse_lidar_frame(
        [1.0, float("inf"), 2.0, 8.0],
        angle_min=-0.15,
        angle_increment=0.1,
        range_min=0.08,
        range_max=8.0,
    )
    assert frame.valid_beams == 4
    assert frame.total_beams == 4
    assert frame.closest_range_m == pytest.approx(1.0)
    assert frame.ranges[1] == pytest.approx(8.0)


def test_lidar_projection_uses_every_near_field_beam_and_robot_pose():
    frame = parse_lidar_frame(
        [1.0, float("inf"), 2.0, 8.0],
        angle_min=-0.15,
        angle_increment=0.1,
        range_min=0.08,
        range_max=8.0,
    )
    obstacles = project_lidar_obstacles(frame, Pose(0.0, 0.0, 0.0))
    assert len(obstacles) == 2
    expected_x = 0.28 + cos(-0.15)
    expected_y = sin(-0.15)
    assert any(
        obstacle.x == pytest.approx(expected_x, abs=0.03)
        and obstacle.y == pytest.approx(expected_y, abs=0.03)
        for obstacle in obstacles
    )


@pytest.mark.parametrize(
    ("ranges", "metadata", "message"),
    [
        ([], {}, "empty"),
        ([float("nan")] * 4, {}, "too few valid beams"),
        ([1.0, float("nan"), float("nan"), float("nan")], {}, "too few valid beams"),
        ([1.0, 1.0], {"range_min": 1.0, "range_max": 1.0}, "range limits"),
        ([1.0, 1.0], {"angle_increment": 0.0}, "angle increment"),
    ],
)
def test_lidar_parser_rejects_empty_corrupt_or_invalid_scans(ranges, metadata, message):
    settings = {
        "angle_min": -0.5,
        "angle_increment": 0.1,
        "range_min": 0.08,
        "range_max": 8.0,
    }
    settings.update(metadata)
    with pytest.raises(ValueError, match=message):
        parse_lidar_frame(ranges, **settings)


def test_lidar_projection_rejects_invalid_geometry_settings():
    frame = parse_lidar_frame(
        [1.0],
        angle_min=0.0,
        angle_increment=0.0,
        range_min=0.08,
        range_max=8.0,
    )
    with pytest.raises(ValueError, match="must be positive"):
        project_lidar_obstacles(frame, Pose(0.0, 0.0, 0.0), obstacle_radius_m=0.0)


def test_lidar_inflation_covers_the_gazebo_wheel_footprint():
    inflation = lidar_point_inflation_for_footprint(0.55, 0.55, 0.16)
    assert inflation + 0.16 == pytest.approx((0.55**2 / 2) ** 0.5)
    assert lidar_point_inflation_for_footprint(0.2, 0.2, 0.2) == 0.0
    with pytest.raises(ValueError, match="positive"):
        lidar_point_inflation_for_footprint(0.0, 0.55, 0.16)


def test_lidar_projection_keeps_dense_beam_coverage():
    frame = parse_lidar_frame(
        [1.0] * 181,
        angle_min=-pi / 2,
        angle_increment=pi / 180,
        range_min=0.08,
        range_max=8.0,
    )
    obstacles = project_lidar_obstacles(
        frame,
        Pose(0.0, 0.0, 0.0),
        maximum_distance_m=2.0,
    )
    assert len(obstacles) > 31


def test_ros_eeg_payload_parser_accepts_valid_three_class_predictions():
    prediction = parse_eeg_prediction_payload(
        {
            "command": "LEFT",
            "probabilities": {"STOP": 0.05, "LEFT": 0.90, "RIGHT": 0.05},
            "created_at": 9.9,
        },
        now=10.0,
    )
    assert prediction.command == Command.LEFT
    assert prediction.confidence == pytest.approx(0.90)


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ([], TypeError),
        ({"command": "LEFT", "probabilities": [], "created_at": 10.0}, ValueError),
        (
            {
                "command": "LEFT",
                "probabilities": {"STOP": 0.1, "LEFT": 0.7, "RIGHT": 0.1},
                "created_at": 10.0,
            },
            ValueError,
        ),
        (
            {
                "command": "LEFT",
                "probabilities": {"STOP": 0.1, "LEFT": True, "RIGHT": 0.1},
                "created_at": 10.0,
            },
            ValueError,
        ),
        (
            {
                "command": "LEFT",
                "probabilities": {"STOP": 0.1, "LEFT": 0.2, "RIGHT": 0.7},
                "created_at": 10.0,
            },
            ValueError,
        ),
    ],
)
def test_ros_eeg_payload_parser_rejects_malformed_or_inconsistent_messages(payload, error):
    with pytest.raises(error):
        parse_eeg_prediction_payload(payload, now=10.0)


def test_ros_eeg_payload_parser_rejects_future_timestamps_but_leaves_staleness_to_gate():
    payload = {
        "command": "STOP",
        "probabilities": {"STOP": 1.0},
        "created_at": 10.1,
    }
    with pytest.raises(ValueError, match="future"):
        parse_eeg_prediction_payload(payload, now=10.0)

    payload["created_at"] = 1.0
    prediction = parse_eeg_prediction_payload(payload, now=10.0)
    assert prediction.created_at == 1.0


def test_actuation_gain_region_selects_and_restores_the_adaptive_body_context():
    assert actuation_gain_region(0.5, 1.2, 3.55, 0.63, 0.68) == ("base", 1.0, 1.0)
    assert actuation_gain_region(2.0, 1.2, 3.55, 0.63, 0.68) == ("low_gain", 0.63, 0.68)
    assert actuation_gain_region(3.55, 1.2, 3.55, 0.63, 0.68) == ("base", 1.0, 1.0)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ((float("nan"), 1.2, 3.55, 0.63, 0.68), "finite"),
        ((2.0, 3.55, 1.2, 0.63, 0.68), "less than"),
        ((2.0, 1.2, 3.55, 0.0, 0.68), "Actuation gain scales"),
        ((2.0, 1.2, 3.55, 0.63, 1.2), "Actuation gain scales"),
    ],
)
def test_actuation_gain_region_rejects_invalid_settings(values, message):
    with pytest.raises(ValueError, match=message):
        actuation_gain_region(*values)


def _guided_rows():
    return [
        {"true_cue": cue, "trial": str(i)}
        for cue in ("REST", "LEFT_FIST", "RIGHT_FIST")
        for i in range(5)
    ]


@pytest.mark.parametrize(
    ("need", "cue"),
    [("LEFT", "LEFT_FIST"), ("RIGHT", "RIGHT_FIST"), ("UNKNOWN", "REST"), ("", "REST")],
)
def test_guided_replay_returns_the_cue_the_route_needs(need, cue):
    guide = GuidedReplay(_guided_rows(), seed=3)
    assert all(guide.next_row(need)["true_cue"] == cue for _ in range(20))


def test_guided_replay_is_repeatable_for_a_seed():
    one, two = GuidedReplay(_guided_rows(), seed=7), GuidedReplay(_guided_rows(), seed=7)
    assert [one.next_row("LEFT")["trial"] for _ in range(10)] == [
        two.next_row("LEFT")["trial"] for _ in range(10)
    ]


def test_guided_replay_needs_all_three_cues():
    rows = [row for row in _guided_rows() if row["true_cue"] != "RIGHT_FIST"]
    with pytest.raises(ValueError, match="REST, LEFT_FIST and RIGHT_FIST"):
        GuidedReplay(rows)
