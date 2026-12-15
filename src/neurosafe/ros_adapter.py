from __future__ import annotations

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, ceil, cos, hypot, isfinite, sin, sqrt
from pathlib import Path
from random import Random
from typing import ClassVar

from .embodied.world import Pose, Twist, wrap
from .models import Command, Decision, Prediction, SafetyResult
from .robot_simulator import CircleObstacle


@dataclass(frozen=True)
class VelocityCommand:
    linear_x: float
    angular_z: float


@dataclass(frozen=True)
class LidarFrame:
    """Validated LaserScan data, with no-return beams represented as range_max."""

    ranges: tuple[float | None, ...]
    angle_min: float
    angle_increment: float
    range_min: float
    range_max: float
    closest_range_m: float
    valid_beams: int
    total_beams: int


def pose_from_quaternion(
    x: float,
    y: float,
    qx: float,
    qy: float,
    qz: float,
    qw: float,
) -> Pose:
    """Convert finite odometry position and a normalised-safe quaternion to a 2D pose."""

    values = (x, y, qx, qy, qz, qw)
    if not all(isfinite(float(value)) for value in values):
        raise ValueError("Odometry position and quaternion must be finite")

    norm = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm < 1e-6:
        raise ValueError("Odometry quaternion must have a non-zero norm")

    qx, qy, qz, qw = (value / norm for value in (qx, qy, qz, qw))
    sin_yaw = 2.0 * (qw * qz + qx * qy)
    cos_yaw = 1.0 - 2.0 * (qy * qy + qz * qz)
    return Pose(float(x), float(y), atan2(sin_yaw, cos_yaw))


def parse_lidar_frame(
    ranges,
    *,
    angle_min: float,
    angle_increment: float,
    range_min: float,
    range_max: float,
    minimum_valid_fraction: float = 0.50,
) -> LidarFrame:
    """Validate a scan and distinguish clear +inf beams from corrupt measurements."""

    try:
        values = tuple(float(value) for value in ranges)
    except (TypeError, ValueError) as exc:
        raise ValueError("LiDAR ranges must be numeric") from exc

    if not values:
        raise ValueError("LiDAR scan is empty")

    metadata = (angle_min, angle_increment, range_min, range_max, minimum_valid_fraction)
    if not all(isfinite(float(value)) for value in metadata):
        raise ValueError("LiDAR metadata must be finite")
    if range_min < 0 or range_max <= range_min:
        raise ValueError("LiDAR range limits are invalid")
    if len(values) > 1 and angle_increment == 0:
        raise ValueError("LiDAR angle increment must be non-zero for multiple beams")
    if not 0 < minimum_valid_fraction <= 1:
        raise ValueError("minimum_valid_fraction must be in (0, 1]")

    normalised: list[float | None] = []
    valid_values: list[float] = []
    for distance in values:
        if distance == float("inf"):
            # Positive infinity is a conventional no-return beam, not an obstacle.
            normalised.append(float(range_max))
            valid_values.append(float(range_max))
        elif isfinite(distance) and range_min <= distance <= range_max:
            normalised.append(distance)
            valid_values.append(distance)
        else:
            normalised.append(None)

    required = max(1, ceil(len(values) * minimum_valid_fraction))
    if len(valid_values) < required:
        raise ValueError(
            f"LiDAR scan has too few valid beams: {len(valid_values)}/{len(values)}"
        )

    return LidarFrame(
        ranges=tuple(normalised),
        angle_min=float(angle_min),
        angle_increment=float(angle_increment),
        range_min=float(range_min),
        range_max=float(range_max),
        closest_range_m=min(valid_values),
        valid_beams=len(valid_values),
        total_beams=len(values),
    )


def lidar_point_inflation_for_footprint(
    footprint_length_m: float,
    footprint_width_m: float,
    controller_radius_m: float,
) -> float:
    """Return extra point radius so controller geometry covers a rectangular footprint."""

    values = (footprint_length_m, footprint_width_m, controller_radius_m)
    if not all(isfinite(value) for value in values):
        raise ValueError("Robot footprint dimensions must be finite")
    if footprint_length_m <= 0 or footprint_width_m <= 0 or controller_radius_m < 0:
        raise ValueError("Robot footprint dimensions must be positive")
    circumscribed_radius = hypot(footprint_length_m / 2, footprint_width_m / 2)
    return max(0.0, circumscribed_radius - controller_radius_m)


def actuation_gain_region(
    x: float,
    start_x: float,
    end_x: float,
    forward_scale: float,
    turn_scale: float,
) -> tuple[str, float, float]:
    """Return the actuator context and gains for the visible Gazebo disturbance zone."""

    values = (x, start_x, end_x, forward_scale, turn_scale)
    if not all(isfinite(value) for value in values):
        raise ValueError("Actuation region values must be finite")
    if start_x >= end_x:
        raise ValueError("Actuation region start must be less than its end")
    if not 0 < forward_scale <= 1 or not 0 < turn_scale <= 1:
        raise ValueError("Actuation gain scales must be in (0, 1]")

    if start_x <= x < end_x:
        return "low_gain", forward_scale, turn_scale
    return "base", 1.0, 1.0


def project_lidar_obstacles(
    frame: LidarFrame,
    pose: Pose,
    *,
    sensor_offset_m: float = 0.28,
    maximum_distance_m: float = 3.0,
    obstacle_radius_m: float = 0.12,
    sensor_yaw_rad: float = 0.0,
) -> tuple[CircleObstacle, ...]:
    """Project every valid near-field beam into world-frame obstacle points.

    ``sensor_yaw_rad`` is the direction the sensor faces relative to the robot (0 front, pi for
    a rear sensor); ``sensor_offset_m`` is its distance from the robot origin along that direction.
    """

    settings = (sensor_offset_m, maximum_distance_m, obstacle_radius_m, sensor_yaw_rad)
    pose_values = (pose.x, pose.y, pose.heading)
    if not all(isfinite(value) for value in (*settings, *pose_values)):
        raise ValueError("LiDAR projection settings and robot pose must be finite")
    if sensor_offset_m < 0 or maximum_distance_m <= 0 or obstacle_radius_m <= 0:
        raise ValueError("LiDAR projection distances and radius must be positive")

    facing = pose.heading + sensor_yaw_rad
    sensor_x = pose.x + sensor_offset_m * cos(facing)
    sensor_y = pose.y + sensor_offset_m * sin(facing)
    obstacles: dict[tuple[int, int], CircleObstacle] = {}

    for index, distance in enumerate(frame.ranges):
        if distance is None or distance < max(frame.range_min, 0.10):
            continue
        if distance >= min(frame.range_max, maximum_distance_m):
            continue

        angle = facing + frame.angle_min + index * frame.angle_increment
        x = sensor_x + distance * cos(angle)
        y = sensor_y + distance * sin(angle)
        # Five-centimetre spatial bins reduce duplicate returns without sparse sampling.
        key = (round(x * 20), round(y * 20))
        obstacles[key] = CircleObstacle(
            key[0] / 20,
            key[1] / 20,
            obstacle_radius_m,
        )

    return tuple(obstacles[key] for key in sorted(obstacles))


def merge_obstacles(*groups: tuple[CircleObstacle, ...]) -> tuple[CircleObstacle, ...]:
    """Union of obstacle sets from several sensors, de-duplicated on the same 5 cm grid."""

    merged: dict[tuple[int, int], CircleObstacle] = {}
    for group in groups:
        for item in group:
            key = (round(item.x * 20), round(item.y * 20))
            current = merged.get(key)
            if current is None or item.radius > current.radius:
                merged[key] = item
    return tuple(merged[key] for key in sorted(merged))


def parse_intent_script(text: str) -> list[tuple[float, float, Command]]:
    """``"0-8:FORWARD,8-12:BACK"`` -> ``[(0, 8, FORWARD), (8, 12, BACK)]`` (seconds from start).

    Spans must be finite, ordered and non-overlapping. This drives the simulated channel hub.
    """

    script: list[tuple[float, float, Command]] = []
    for part in (item.strip() for item in text.split(",")):
        if not part:
            continue
        span, separator, name = part.partition(":")
        start_text, dash, end_text = span.partition("-")
        if not separator or not dash:
            raise ValueError(f"intent span must look like 'start-end:COMMAND', got {part!r}")
        try:
            start, end, command = float(start_text), float(end_text), Command(name.strip().upper())
        except ValueError as exc:
            raise ValueError(f"bad intent span {part!r}: {exc}") from exc
        if not (isfinite(start) and isfinite(end) and 0 <= start < end):
            raise ValueError(f"intent span {part!r} needs finite 0 <= start < end")
        if script and start < script[-1][1]:
            raise ValueError(f"intent span {part!r} overlaps the previous one")
        script.append((start, end, command))
    return script


def controller_speed_scale(result: SafetyResult, restricted_speed_scale: float) -> float:
    """Speed fraction handed to the motor controller for a gated command.

    The gate caps BACK at ``reverse_speed_scale`` of the normal speed, but the controller's own
    reverse speed is already that slow, so applying the cap a second time would crawl. For BACK the
    controller therefore gets 1.0 when the gate executes and the restricted scale when it
    restricts; every other command keeps the gate's scale.
    """

    if result.output_command != Command.BACK:
        return result.speed_scale
    if result.speed_scale <= 0 or result.decision == Decision.SAFE_STOP:
        return 0.0
    return 1.0 if result.decision == Decision.EXECUTE else min(1.0, restricted_speed_scale)


def body_velocity_from_poses(before: Pose, after: Pose, dt: float) -> Twist | None:
    """Body-frame forward speed and turn rate between two odometry poses ``dt`` seconds apart.

    Returns None when ``dt`` is outside a sane control-tick range (0.02 s to 0.5 s) or any value
    is not finite, so a stalled or corrupt odometry stream is never turned into a measurement.
    """

    values = (before.x, before.y, before.heading, after.x, after.y, after.heading, dt)
    if not all(isfinite(v) for v in values) or not 0.02 <= dt <= 0.5:
        return None
    forward = (
        (after.x - before.x) * cos(before.heading) + (after.y - before.y) * sin(before.heading)
    ) / dt
    return Twist(forward, wrap(after.heading - before.heading) / dt)


def parse_eeg_prediction_payload(
    payload: object,
    *,
    now: float,
    future_tolerance_s: float = 0.05,
) -> Prediction:
    """Parse and validate one ROS EEG message before it reaches the safety policy."""

    if not isinstance(payload, dict):
        raise TypeError("EEG prediction payload must be a JSON object")
    if not isfinite(now) or not isfinite(future_tolerance_s) or future_tolerance_s < 0:
        raise ValueError("EEG payload validation clock and tolerance must be finite")

    try:
        raw_probabilities = payload["probabilities"]
        if not isinstance(raw_probabilities, dict) or not raw_probabilities:
            raise ValueError("EEG probabilities must be a non-empty object")
        if any(isinstance(value, bool) for value in raw_probabilities.values()):
            raise ValueError("EEG probabilities cannot be boolean values")
        probabilities = {
            Command(name): float(value) for name, value in raw_probabilities.items()
        }
        command = Command(payload["command"])
        created_at = float(payload["created_at"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Malformed EEG prediction payload") from exc

    prediction = Prediction(command, probabilities, created_at)
    if not isfinite(created_at) or not prediction.valid:
        raise ValueError("EEG prediction contains an invalid probability vector or timestamp")
    if created_at > now + future_tolerance_s:
        raise ValueError("EEG prediction timestamp is in the future")
    if command != max(probabilities, key=probabilities.get):
        raise ValueError("EEG command does not match the highest class probability")
    return prediction


CHANNEL_MAX_AGE_S = 1.0  # reject delayed multichannel messages before they become evidence


def parse_channel_readings(
    payload: object,
    *,
    now: float,
    future_tolerance_s: float = 0.05,
    max_age_s: float = CHANNEL_MAX_AGE_S,
) -> tuple[dict[str, dict[Command, float]], tuple[str, ...], float]:
    """Validate one multichannel message: ``{"created_at": t, "channels": {name: {cmd: p}}}``.

    A malformed *message* (not an object, no usable timestamp, a timestamp in the future or older
    than ``max_age_s``) raises ``TypeError`` or ``ValueError``. A malformed *channel* is dropped and named in the second result, so one
    broken microphone cannot silence a healthy EEG channel (each channel must work alone). Returns
    the readings of the valid channels, the rejected channel names and the message timestamp.
    """

    from .channels import CHANNELS

    if not isinstance(payload, dict):
        raise TypeError("channel message must be a JSON object")
    if not isfinite(now) or not isfinite(future_tolerance_s) or future_tolerance_s < 0:
        raise ValueError("validation clock and tolerance must be finite")
    if not isfinite(max_age_s) or max_age_s <= 0:
        raise ValueError("max_age_s must be finite and positive")
    try:
        created_at = float(payload["created_at"])
        raw_channels = payload["channels"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("channel message needs created_at and channels") from exc
    if not isfinite(created_at) or created_at > now + future_tolerance_s:
        raise ValueError("channel message timestamp is invalid or in the future")
    if now - created_at > max_age_s:
        raise ValueError(f"channel message is stale ({now - created_at:.2f} s old)")
    if not isinstance(raw_channels, dict):
        raise TypeError("channels must be a JSON object")
    readings: dict[str, dict[Command, float]] = {}
    rejected: list[str] = []
    for name, raw in raw_channels.items():
        try:
            if name not in CHANNELS:
                raise ValueError("unknown channel")
            if not isinstance(raw, dict) or not raw:
                raise ValueError("empty reading")
            if any(isinstance(v, bool) for v in raw.values()):
                raise ValueError("boolean probability")
            values = {Command(key): float(v) for key, v in raw.items()}
            if not all(isfinite(v) and 0.0 <= v <= 1.0 for v in values.values()):
                raise ValueError("probability outside [0, 1]")
            if abs(sum(values.values()) - 1.0) > 0.02:
                raise ValueError("probabilities do not sum to 1")
        except (TypeError, ValueError, OverflowError):
            rejected.append(str(name))
            continue
        readings[name] = values
    return readings, tuple(rejected), created_at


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
    if command == Command.BACK:
        return VelocityCommand(-normal_speed_mps * bounded_scale, 0.0)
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
    bounded_scale = min(1.0, max(0.0, float(speed_scale)))
    if command == Command.BACK:  # the gate already checked the rear; slow and straight
        return VelocityCommand(-normal_speed_mps * 0.3 * bounded_scale, 0.0)
    if obstacle_distance_m is None or obstacle_distance_m < minimum_obstacle_distance_m:
        return VelocityCommand(0.0, 0.0)
    if command == Command.STOP:
        return VelocityCommand(0.0, 0.0)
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


class GuidedReplay:
    """Pick recorded trials of the cue the planned route needs, like the 2D closed-loop study.

    The simulated operator imagines the movement the route needs (LEFT_FIST for a waypoint on
    the left, RIGHT_FIST on the right). Until the route is known it replays REST trials, which the
    SafetyGate maps to STOP. Rows are drawn at random from the matching cue with a fixed seed.
    """

    CUE_POOLS: ClassVar[dict[str, str]] = {"REST": "REST", "LEFT_FIST": "LEFT", "RIGHT_FIST": "RIGHT"}

    def __init__(self, rows: list[dict[str, str]], seed: int = 0) -> None:
        self.pools: dict[str, list[dict[str, str]]] = {"REST": [], "LEFT": [], "RIGHT": []}
        for row in rows:
            pool = self.CUE_POOLS.get(row.get("true_cue", ""))
            if pool:
                self.pools[pool].append(row)
        if not all(self.pools.values()):
            raise ValueError("guided replay needs REST, LEFT_FIST and RIGHT_FIST rows")
        self._random = Random(seed)

    def next_row(self, need: str) -> dict[str, str]:
        pool = self.pools[need if need in ("LEFT", "RIGHT") else "REST"]
        return self._random.choice(pool)


def steering_intent(
    pose: Pose,
    route: Sequence[tuple[float, float]],
    goal: tuple[float, float],
    straight_tolerance_rad: float = 0.2,
) -> Command:
    """What a simulated operator would ask for to follow the planned route.

    FORWARD when the next waypoint (else the goal) is within ``straight_tolerance_rad`` of the
    heading, otherwise LEFT or RIGHT toward it. ``RecordedIntent.need`` can only say LEFT or
    RIGHT, which leaves a chair that is already pointing the right way hunting left and right.
    """

    if not isfinite(straight_tolerance_rad) or straight_tolerance_rad < 0:
        raise ValueError("straight_tolerance_rad must be finite and non-negative")
    target = route[0] if route else goal
    angle = wrap(atan2(target[1] - pose.y, target[0] - pose.x) - pose.heading)
    if abs(angle) <= straight_tolerance_rad:
        return Command.FORWARD
    return Command.LEFT if angle > 0 else Command.RIGHT



def fresh_value(
    value: float | None, received_at: float | None, now: float, max_age_s: float
) -> float | None:
    """Return a sensor value only while its monotonic-clock timestamp is fresh.

    A stalled, missing or future-dated rear lidar reading is unknown, never clear.
    """

    if value is None or received_at is None or not isfinite(value):
        return None
    if not isfinite(now) or not isfinite(received_at) or not isfinite(max_age_s):
        return None
    if max_age_s < 0:
        return None
    age = now - received_at
    return value if 0.0 <= age <= max_age_s else None
