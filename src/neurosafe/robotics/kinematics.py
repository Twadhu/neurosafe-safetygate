"""Bounded forward kinematics for a bilateral 7-DOF virtual robot arm."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import cos, radians, sin

import numpy as np

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
# Pitch, roll and elbow flexion using the existing Studio IK conventions.
ARM_DIRECTIONS = {
    "ARM_RAISE": (116.0, 0.0, 12.0),
    "ARM_LOWER": (8.0, 0.0, 16.0),
    "ARM_BACK": (-34.0, 0.0, 10.0),
    "ARM_SIDE": (0.0, -67.0, 8.0),
    "ARM_INWARD": (36.0, 34.0, 30.0),
    "ARM_UP_FORWARD": (99.0, 0.0, 10.0),
}


@dataclass(frozen=True)
class ArmPose:
    shoulder_pitch_deg: float = 8.0
    shoulder_yaw_deg: float = 0.0
    shoulder_roll_deg: float = 0.0
    elbow_flex_deg: float = 58.0
    forearm_roll_deg: float = 0.0
    wrist_pitch_deg: float = 0.0
    wrist_yaw_deg: float = 0.0
    finger_curl: tuple[float, float, float, float, float] = (0.04, 0.04, 0.04, 0.04, 0.04)
    thumb_opposition: float = 0.12

    def __post_init__(self) -> None:
        joint_values = (
            self.shoulder_pitch_deg, self.shoulder_yaw_deg, self.shoulder_roll_deg,
            self.elbow_flex_deg, self.forearm_roll_deg, self.wrist_pitch_deg, self.wrist_yaw_deg,
        )
        if not all(-180 <= value <= 180 for value in joint_values):
            raise ValueError("Arm joint angles must be between -180 and 180 degrees")
        if len(self.finger_curl) != 5 or any(not 0 <= value <= 1 for value in self.finger_curl):
            raise ValueError("Exactly five finger-curl values between 0 and 1 are required")
        if not 0 <= self.thumb_opposition <= 1:
            raise ValueError("Thumb opposition must be between 0 and 1")


@dataclass(frozen=True)
class RobotPose:
    left: ArmPose = ArmPose()
    right: ArmPose = ArmPose()


@dataclass(frozen=True)
class ArmSkeleton:
    side: str
    bones: tuple[tuple[str, np.ndarray], ...]
    joints: np.ndarray
    labels: tuple[str, ...]


def neutral_pose() -> RobotPose:
    return RobotPose()


def side_sign(side: str) -> float:
    return -1.0 if side == "LEFT" else 1.0


def _arm_target(current: ArmPose, intent: str, side: str) -> ArmPose:
    open_fingers = (0.04, 0.04, 0.04, 0.04, 0.04)
    closed_fingers = (0.94, 0.94, 0.94, 0.94, 0.94)
    if intent == f"OPEN_{side}_HAND":
        return replace(current, finger_curl=open_fingers, thumb_opposition=0.12)
    if intent == f"CLOSE_{side}_HAND":
        return replace(current, finger_curl=closed_fingers, thumb_opposition=0.82)
    if intent == f"{side}_PINCH":
        return replace(
            current, finger_curl=(0.04, 0.94, 0.04, 0.04, 0.04), thumb_opposition=1.0
        )
    finger_actions = {
        f"{side}_INDEX_FLEX": 1,
        f"{side}_MIDDLE_FLEX": 2,
        f"{side}_RING_FLEX": 3,
        f"{side}_PINKY_FLEX": 4,
    }
    if intent in finger_actions:
        curls = list(current.finger_curl)
        curls[finger_actions[intent]] = 0.94
        return replace(current, finger_curl=tuple(curls))
    if intent == f"{side}_THUMB_OPPOSE":
        curls = list(current.finger_curl)
        curls[0] = 0.75
        return replace(current, finger_curl=tuple(curls), thumb_opposition=1.0)
    if intent == f"{side}_ARM_REACH":
        return replace(
            current,
            shoulder_pitch_deg=48.0,
            shoulder_yaw_deg=side_sign(side) * 12.0,
            elbow_flex_deg=18.0,
            wrist_pitch_deg=-8.0,
        )
    suffix = intent.removeprefix(f"{side}_")
    if suffix in ARM_DIRECTIONS:
        pitch, roll, elbow = ARM_DIRECTIONS[suffix]
        return replace(
            current,
            shoulder_pitch_deg=pitch,
            shoulder_roll_deg=roll,
            shoulder_yaw_deg=0,
            elbow_flex_deg=elbow,
        )
    if intent == f"{side}_ELBOW_EXTEND":
        return replace(current, elbow_flex_deg=8.0)
    if intent == f"{side}_WRIST_ROTATE_OUT":
        return replace(current, forearm_roll_deg=-80.0)
    if intent == f"{side}_ELBOW_FLEX":
        return replace(current, elbow_flex_deg=112.0)
    if intent == f"{side}_WRIST_ROTATE":
        return replace(current, forearm_roll_deg=95.0)
    return current


def pose_for_intent(current: RobotPose, intent: str) -> RobotPose:
    """Map one supported command into a safe target joint pose."""
    action = intent.strip().upper()
    if action in {"HOLD", "REST", "SAFE_STOP"}:
        return current
    if action == "RETURN_NEUTRAL":
        return neutral_pose()
    if action == "OPEN_BOTH_HANDS":
        return RobotPose(
            _arm_target(current.left, "OPEN_LEFT_HAND", "LEFT"),
            _arm_target(current.right, "OPEN_RIGHT_HAND", "RIGHT"),
        )
    if action == "CLOSE_BOTH_HANDS":
        return RobotPose(
            _arm_target(current.left, "CLOSE_LEFT_HAND", "LEFT"),
            _arm_target(current.right, "CLOSE_RIGHT_HAND", "RIGHT"),
        )
    if action == "BILATERAL_REACH":
        return RobotPose(
            _arm_target(current.left, "LEFT_ARM_REACH", "LEFT"),
            _arm_target(current.right, "RIGHT_ARM_REACH", "RIGHT"),
        )
    if action.removeprefix("BOTH_") in ARM_DIRECTIONS and action.startswith("BOTH_"):
        suffix = action.removeprefix("BOTH_")
        return RobotPose(
            _arm_target(current.left, f"LEFT_{suffix}", "LEFT"),
            _arm_target(current.right, f"RIGHT_{suffix}", "RIGHT"),
        )
    for side in ("LEFT", "RIGHT"):
        if action in {f"OPEN_{side}_HAND", f"CLOSE_{side}_HAND"}:
            arm = _arm_target(getattr(current, side.lower()), action, side)
            return replace(current, **{side.lower(): arm})
    if action.startswith("LEFT_"):
        return replace(current, left=_arm_target(current.left, action, "LEFT"))
    if action.startswith("RIGHT_"):
        return replace(current, right=_arm_target(current.right, action, "RIGHT"))
    raise ValueError(f"Unsupported robot intent: {intent}")


def interpolate_pose(start: RobotPose, end: RobotPose, amount: float) -> RobotPose:
    """Linearly interpolate bounded joint targets for smooth virtual motion."""
    t = min(1.0, max(0.0, float(amount)))

    def mix_arm(a: ArmPose, b: ArmPose) -> ArmPose:
        scalar_names = (
            "shoulder_pitch_deg", "shoulder_yaw_deg", "shoulder_roll_deg",
            "elbow_flex_deg", "forearm_roll_deg", "wrist_pitch_deg",
            "wrist_yaw_deg", "thumb_opposition",
        )
        values = {
            name: getattr(a, name) + (getattr(b, name) - getattr(a, name)) * t
            for name in scalar_names
        }
        values["finger_curl"] = tuple(
            left + (right - left) * t
            for left, right in zip(a.finger_curl, b.finger_curl, strict=True)
        )
        return ArmPose(**values)

    return RobotPose(mix_arm(start.left, end.left), mix_arm(start.right, end.right))


def _rx(angle_deg: float) -> np.ndarray:
    angle = radians(angle_deg)
    return np.array(
        [[1, 0, 0], [0, cos(angle), -sin(angle)], [0, sin(angle), cos(angle)]],
        dtype=float,
    )


def _ry(angle_deg: float) -> np.ndarray:
    angle = radians(angle_deg)
    return np.array(
        [[cos(angle), 0, sin(angle)], [0, 1, 0], [-sin(angle), 0, cos(angle)]],
        dtype=float,
    )


def _rz(angle_deg: float) -> np.ndarray:
    angle = radians(angle_deg)
    return np.array(
        [[cos(angle), -sin(angle), 0], [sin(angle), cos(angle), 0], [0, 0, 1]],
        dtype=float,
    )


def arm_forward_kinematics(pose: ArmPose, side: str) -> ArmSkeleton:
    """Return 3D bone polylines and joint locations for one robot arm."""
    side = side.upper()
    if side not in {"LEFT", "RIGHT"}:
        raise ValueError("Arm side must be LEFT or RIGHT")
    sign = side_sign(side)
    shoulder = np.array([sign * 0.48, 0.0, 1.42])
    upper_rotation = (
        _rz(sign * pose.shoulder_yaw_deg)
        @ _ry(sign * pose.shoulder_roll_deg)
        @ _rx(pose.shoulder_pitch_deg)
    )
    elbow = shoulder + upper_rotation @ np.array([0.0, 0.0, -0.43])
    forearm_rotation = upper_rotation @ _rx(pose.elbow_flex_deg)
    wrist = elbow + forearm_rotation @ np.array([0.0, 0.0, -0.36])
    hand_rotation = (
        forearm_rotation @ _rz(pose.forearm_roll_deg)
        @ _rx(pose.wrist_pitch_deg) @ _ry(pose.wrist_yaw_deg)
    )
    forward = hand_rotation @ np.array([0.0, 0.0, -1.0])
    lateral = hand_rotation @ np.array([1.0, 0.0, 0.0])
    palm_tip = wrist + forward * 0.16
    bones: list[tuple[str, np.ndarray]] = [
        ("upper_arm", np.vstack([shoulder, elbow])),
        ("forearm", np.vstack([elbow, wrist])),
        ("palm", np.vstack([wrist, palm_tip])),
    ]

    finger_offsets = (-0.035, -0.012, 0.012, 0.035)
    finger_lengths = (0.047, 0.034, 0.026)
    for finger_name, offset, curl in zip(
        FINGER_NAMES[1:], finger_offsets, pose.finger_curl[1:], strict=True
    ):
        base = palm_tip + lateral * offset
        points = [base]
        distance = base.copy()
        angle = curl * 94.0
        for segment, length in enumerate(finger_lengths):
            segment_rotation = hand_rotation @ _rx(angle * (segment + 1) / 3.0)
            direction = segment_rotation @ np.array([0.0, 0.0, -1.0])
            distance = distance + direction * length
            points.append(distance.copy())
        bones.append((f"finger_{finger_name}", np.asarray(points)))

    thumb_base = wrist + forward * 0.105 - lateral * 0.072
    opposition = pose.thumb_opposition
    thumb_direction = (
        forward * (0.48 + 0.24 * opposition)
        + lateral * (0.35 + 0.38 * opposition)
        + np.array([0.0, 0.0, 0.08])
    )
    thumb_direction = thumb_direction / np.linalg.norm(thumb_direction)
    thumb_curl = pose.finger_curl[0]
    thumb_middle = thumb_base + thumb_direction * 0.052
    thumb_tip = thumb_middle + thumb_direction * (0.039 * (1.0 - 0.25 * thumb_curl))
    bones.append(("thumb", np.vstack([thumb_base, thumb_middle, thumb_tip])))

    fingertip_points = [
        points[-1] for name, points in bones if name.startswith("finger_") or name == "thumb"
    ]
    joint_points = np.vstack([shoulder, elbow, wrist, palm_tip, *fingertip_points])
    labels = ("shoulder", "elbow", "wrist", "palm", "index", "middle", "ring", "pinky", "thumb")
    return ArmSkeleton(side, tuple(bones), joint_points, labels)
