import csv

import pytest

from neurosafe.models import Command
from neurosafe.ros_adapter import (
    build_eeg_prediction_payload,
    command_to_velocity,
    load_replay_rows,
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
