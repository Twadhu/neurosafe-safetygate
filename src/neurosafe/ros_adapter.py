from __future__ import annotations

import csv
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from .models import Command


@dataclass(frozen=True)
class VelocityCommand:
    linear_x: float
    angular_z: float


def command_to_velocity(
    command: Command,
    speed_scale: float,
    normal_speed_mps: float = 0.5,
    turning_speed_radps: float = 1.2,
) -> VelocityCommand:
    """Map a SafetyGate output to a differential-drive velocity command."""
    bounded_scale = min(1.0, max(0.0, float(speed_scale)))
    if command == Command.STOP:
        return VelocityCommand(0.0, 0.0)
    if command == Command.FORWARD:
        return VelocityCommand(normal_speed_mps * bounded_scale, 0.0)
    if command == Command.LEFT:
        return VelocityCommand(0.0, turning_speed_radps * bounded_scale)
    if command == Command.RIGHT:
        return VelocityCommand(0.0, -turning_speed_radps * bounded_scale)
    raise ValueError(f"Unsupported command: {command}")


def shared_control_velocity(
    command: Command,
    speed_scale: float,
    obstacle_distance_m: float | None,
    normal_speed_mps: float = 0.5,
    turning_speed_radps: float = 1.2,
    minimum_obstacle_distance_m: float = 0.35,
) -> VelocityCommand:
    """Blend EEG steering with cautious autonomous forward motion.

    LEFT and RIGHT express steering intent. Forward motion is supplied by the
    shared controller only while lidar reports sufficient clearance.
    """
    if obstacle_distance_m is None or obstacle_distance_m < minimum_obstacle_distance_m:
        return VelocityCommand(0.0, 0.0)
    if command == Command.STOP:
        return VelocityCommand(0.0, 0.0)
    bounded_scale = min(1.0, max(0.0, float(speed_scale)))
    forward = normal_speed_mps * 0.45 * bounded_scale
    if command == Command.LEFT:
        return VelocityCommand(forward, turning_speed_radps * bounded_scale)
    if command == Command.RIGHT:
        return VelocityCommand(forward, -turning_speed_radps * bounded_scale)
    return VelocityCommand(normal_speed_mps * bounded_scale, 0.0)


def load_replay_rows(
    path: str | Path,
    held_out_subject: int | None = None,
) -> list[dict[str, str]]:
    """Load recorded EEG predictions and optionally select one participant.

    The current three-class Safety Intelligence Lab export identifies people
    with a `participant` column. Earlier two-class evaluation files use
    `held_out_subject`; both formats remain supported.
    """
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        rows = list(reader)

    if held_out_subject is not None:
        if "participant" in columns:
            subject_column = "participant"
        elif "held_out_subject" in columns:
            subject_column = "held_out_subject"
        else:
            raise ValueError(
                "EEG replay CSV must contain participant or held_out_subject"
            )
        try:
            selected_subject = int(held_out_subject)
            rows = [
                row for row in rows if int(row[subject_column]) == selected_subject
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid participant values in {subject_column}") from exc

    if not rows:
        raise ValueError("No EEG prediction rows matched the replay request")
    return rows


def build_eeg_prediction_payload(
    row: dict[str, str],
    created_at: float,
) -> dict[str, object]:
    """Convert one recorded EEG CSV row into a validated ROS 2 prediction.

    The three-class lab export includes REST, LEFT and RIGHT probabilities.
    Legacy two-class files remain readable but cannot represent a REST class.
    """
    try:
        timestamp = float(created_at)
    except (TypeError, ValueError) as exc:
        raise ValueError("created_at must be a finite timestamp") from exc
    if not isfinite(timestamp):
        raise ValueError("created_at must be a finite timestamp")

    has_rest = "rest_probability" in row and row["rest_probability"] not in ("", None)
    fields = (
        {
            Command.STOP: "rest_probability",
            Command.LEFT: "left_probability",
            Command.RIGHT: "right_probability",
        }
        if has_rest
        else {
            Command.LEFT: "left_probability",
            Command.RIGHT: "right_probability",
        }
    )
    try:
        probabilities = {command: float(row[field]) for command, field in fields.items()}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("EEG replay row is missing a valid class probability") from exc

    values = tuple(probabilities.values())
    if any(not isfinite(value) or value < 0.0 or value > 1.0 for value in values):
        raise ValueError("EEG probabilities must be finite values in [0, 1]")
    if abs(sum(values) - 1.0) > 1e-6:
        raise ValueError("EEG probabilities must sum to 1")

    command = max(probabilities, key=probabilities.get)
    payload: dict[str, object] = {
        "command": command.value,
        "probabilities": {
            name.value: value for name, value in probabilities.items()
        },
        "created_at": timestamp,
    }

    participant = row.get("participant") or row.get("held_out_subject")
    if participant not in (None, ""):
        try:
            payload["participant"] = int(participant)
        except (TypeError, ValueError) as exc:
            raise ValueError("EEG replay participant must be an integer") from exc

    trial = row.get("trial") or row.get("start_sample")
    if trial not in (None, ""):
        try:
            payload["trial"] = int(trial)
        except (TypeError, ValueError) as exc:
            raise ValueError("EEG replay trial identifier must be an integer") from exc

    run = row.get("run")
    if run not in (None, ""):
        try:
            payload["run"] = int(run)
        except (TypeError, ValueError) as exc:
            raise ValueError("EEG replay run identifier must be an integer") from exc

    truth = row.get("true_cue") or row.get("truth")
    if truth:
        payload["truth"] = str(truth)

    return payload
