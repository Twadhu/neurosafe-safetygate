from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from neurosafe.live_telemetry import (
    LiveTelemetryBuffer,
    lidar_world_points,
    quaternion_to_yaw,
)


def test_quaternion_to_yaw_normalises_and_rejects_invalid_values():
    half = 2 ** -0.5
    assert quaternion_to_yaw(0.0, 0.0, half * 3, half * 3) == pytest.approx(1.57079632679)
    with pytest.raises(ValueError, match="non-zero"):
        quaternion_to_yaw(0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite"):
        quaternion_to_yaw(float("nan"), 0.0, 0.0, 1.0)


def test_lidar_world_projection_uses_robot_heading_and_front_sensor_offset():
    scan = {
        "ranges": [1.0, float("inf"), float("nan"), 8.0],
        "angle_min": 0.0,
        "angle_increment": 0.1,
        "range_min": 0.08,
        "range_max": 8.0,
    }
    pose = {"x": 1.0, "y": 2.0, "z": 0.16, "heading": 1.57079632679}
    points = lidar_world_points(scan, pose)
    assert len(points) == 1
    assert points[0][0] == pytest.approx(1.0, abs=1e-6)
    assert points[0][1] == pytest.approx(3.28, abs=1e-6)
    assert points[0][2] == pytest.approx(0.24)


def test_lidar_world_projection_returns_empty_for_invalid_metadata():
    scan = {
        "ranges": [1.0, 1.0],
        "angle_min": 0.0,
        "angle_increment": 0.0,
        "range_min": 0.08,
        "range_max": 8.0,
    }
    assert lidar_world_points(scan, {"x": 0, "y": 0, "heading": 0}) == []


def test_live_telemetry_buffer_collects_eeg_status_and_histories():
    buffer = LiveTelemetryBuffer(history_limit=4)
    buffer.update_eeg_json(
        json.dumps(
            {
                "command": "LEFT",
                "probabilities": {"STOP": 0.05, "LEFT": 0.90, "RIGHT": 0.05},
                "created_at": 123.0,
                "participant": 4,
                "trial": 12,
            }
        )
    )
    buffer.update_status_json(
        json.dumps(
            {
                "requested_command": "LEFT",
                "gated_intent": "LEFT",
                "eeg_gate_decision": "EXECUTE",
                "motor_skill": "arc_left",
                "spiking_events": 42,
                "spikes": 13,
                "body_forward_gain": 0.82,
                "body_turn_gain": 0.91,
                "body_predicted_forward_mps": 0.18,
                "body_measured_forward_mps": 0.11,
                "body_predicted_turn_radps": 0.22,
                "body_measured_turn_radps": 0.17,
                "plant_forward_scale": 0.63,
                "plant_turn_scale": 0.68,
                "swept_clearance_m": 0.36,
                "motion_gate_decision": "RESTRICT",
                "motion_gate_reason": "reduced speed near clearance boundary",
                "neural_activity": {
                    "input_command": "LEFT",
                    "gated_intent": "LEFT",
                    "eeg_gate_decision": "RESTRICT",
                    "gated_intent_rate": 0.92,
                    "fired_neurons": ["arc_left"],
                    "selected_neuron": "arc_left",
                    "membrane_potentials": {"arc_left": 0.71, "arc_right": 0.04},
                    "input_rate_code": {
                        "LEFT": {"probability": 0.90, "event_count": 11, "bins": [True] * 11 + [False]}
                    },
                },
            }
        )
    )
    snapshot = buffer.snapshot()
    assert snapshot["eeg"]["command"] == "LEFT"
    assert snapshot["eeg"]["probabilities"]["LEFT"] == pytest.approx(0.90)
    assert snapshot["status"]["motor_skill"] == "arc_left"
    assert snapshot["history"][-1]["spiking_events"] == pytest.approx(42)
    assert snapshot["history"][-1]["body_forward_gain"] == pytest.approx(0.82)
    assert snapshot["history"][-1]["body_predicted_forward_mps"] == pytest.approx(0.18)
    assert snapshot["history"][-1]["body_measured_forward_mps"] == pytest.approx(0.11)
    assert snapshot["history"][-1]["body_predicted_turn_radps"] == pytest.approx(0.22)
    assert snapshot["history"][-1]["body_measured_turn_radps"] == pytest.approx(0.17)
    assert snapshot["history"][-1]["swept_clearance_m"] == pytest.approx(0.36)
    assert snapshot["history"][-1]["motion_gate_decision"] == "RESTRICT"
    assert snapshot["history"][-1]["neural_activity"]["fired_neurons"] == ["arc_left"]
    assert snapshot["history"][-1]["neural_activity"]["gated_intent"] == "LEFT"
    assert snapshot["history"][-1]["neural_activity"]["eeg_gate_decision"] == "RESTRICT"
    assert snapshot["history"][-1]["neural_activity"]["gated_intent_rate"] == pytest.approx(0.92)
    assert len(snapshot["eeg_history"]) == 1
    assert snapshot["ages_s"]["eeg"] >= 0
    assert snapshot["ages_s"]["status"] >= 0


def test_live_telemetry_buffer_collects_lidar_odometry_and_velocity():
    buffer = LiveTelemetryBuffer()
    scan = SimpleNamespace(
        ranges=[1.0, 2.0],
        angle_min=-0.2,
        angle_increment=0.2,
        range_min=0.08,
        range_max=8.0,
    )
    buffer.update_scan(scan)

    half = 2 ** -0.5
    odometry = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=1.0, y=2.0, z=0.16),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=half, w=half),
            )
        ),
        twist=SimpleNamespace(
            twist=SimpleNamespace(
                linear=SimpleNamespace(x=0.2),
                angular=SimpleNamespace(z=0.1),
            )
        ),
    )
    buffer.update_odometry(odometry)
    buffer.update_cmd_vel(
        SimpleNamespace(
            linear=SimpleNamespace(x=0.22),
            angular=SimpleNamespace(z=0.12),
        )
    )
    snapshot = buffer.snapshot()
    assert len(snapshot["scan"]["ranges"]) == 2
    assert snapshot["odometry"]["x"] == pytest.approx(1.0)
    assert snapshot["odometry"]["heading"] == pytest.approx(1.57079632679)
    assert snapshot["path"][-1]["y"] == pytest.approx(2.0)
    assert snapshot["cmd_vel"]["linear_x_mps"] == pytest.approx(0.22)
    assert {"scan", "odometry", "cmd_vel"} <= set(snapshot["ages_s"])


def test_ros_string_message_callbacks_forward_the_message_data():
    buffer = LiveTelemetryBuffer()
    buffer.on_eeg_message(
        SimpleNamespace(
            data=json.dumps(
                {"command": "RIGHT", "probabilities": {"STOP": 0.1, "LEFT": 0.1, "RIGHT": 0.8}}
            )
        )
    )
    buffer.on_status_message(
        SimpleNamespace(data=json.dumps({"motor_skill": "arc_right", "spikes": 7}))
    )
    snapshot = buffer.snapshot()
    assert snapshot["eeg"]["command"] == "RIGHT"
    assert snapshot["status"]["motor_skill"] == "arc_right"
    assert snapshot["history"][-1]["spikes"] == pytest.approx(7)


def test_live_telemetry_buffer_rejects_bad_messages_without_crashing():
    buffer = LiveTelemetryBuffer()
    buffer.update_eeg_json("{not-json")
    buffer.update_status_json("[]")
    buffer.update_scan(SimpleNamespace(ranges="bad", angle_min=0))
    snapshot = buffer.snapshot()
    assert snapshot["eeg"] is None
    assert snapshot["status"] is None
    assert len(snapshot["errors"]) == 3


def test_live_telemetry_history_is_bounded_and_can_be_reset():
    buffer = LiveTelemetryBuffer(history_limit=2, path_limit=2)
    for index in range(4):
        buffer.update_status_json(json.dumps({"spikes": index}))
    assert len(buffer.snapshot()["history"]) == 2
    buffer.reset_history()
    assert buffer.snapshot()["history"] == []
