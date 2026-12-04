"""Deterministic, confidence-gated replay engine for virtual upper limbs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import time
from typing import Any

import numpy as np

from ..models import Command, Decision, Prediction, RobotContext, SafetyResult
from ..safety_gate import SafetyGate, SafetyGateConfig
from .kinematics import RobotPose, interpolate_pose, neutral_pose, pose_for_intent
from .signals import SignalEvent, SignalSequence


@dataclass(frozen=True)
class ReplayFrame:
    time_s: float
    pose: RobotPose
    active_event: int


@dataclass(frozen=True)
class ReplayEventResult:
    event_index: int
    timestamp_s: float
    intent: str
    true_label: str
    confidence: float
    decision: str
    output_command: str
    speed_scale: float
    executed: bool
    reason: str
    note: str


@dataclass(frozen=True)
class ReplayResult:
    signal_id: str
    signal_name: str
    source_type: str
    fps: int
    duration_s: float
    frames: tuple[ReplayFrame, ...]
    events: tuple[ReplayEventResult, ...]
    initial_pose: RobotPose

    @property
    def safe_stop_count(self) -> int:
        return sum(row.decision == Decision.SAFE_STOP.value for row in self.events)

    @property
    def restricted_count(self) -> int:
        return sum(row.decision == Decision.RESTRICT.value for row in self.events)

    @property
    def executed_count(self) -> int:
        return sum(row.executed for row in self.events)

    def event_rows(self) -> list[dict[str, Any]]:
        return [asdict(event) for event in self.events]

    def frame_rows(self) -> list[dict[str, Any]]:
        rows = []
        for frame in self.frames:
            rows.append(
                {
                    "time_s": frame.time_s,
                    "active_event": frame.active_event,
                    "left_shoulder_pitch_deg": frame.pose.left.shoulder_pitch_deg,
                    "left_elbow_flex_deg": frame.pose.left.elbow_flex_deg,
                    "left_wrist_roll_deg": frame.pose.left.forearm_roll_deg,
                    "left_finger_curl_mean": float(np.mean(frame.pose.left.finger_curl)),
                    "right_shoulder_pitch_deg": frame.pose.right.shoulder_pitch_deg,
                    "right_elbow_flex_deg": frame.pose.right.elbow_flex_deg,
                    "right_wrist_roll_deg": frame.pose.right.forearm_roll_deg,
                    "right_finger_curl_mean": float(np.mean(frame.pose.right.finger_curl)),
                }
            )
        return rows


def _command_for_intent(intent: str) -> Command:
    if intent in {"HOLD", "REST", "SAFE_STOP"}:
        return Command.STOP
    if intent.startswith("LEFT_") or intent in {"OPEN_LEFT_HAND", "CLOSE_LEFT_HAND"}:
        return Command.LEFT
    if intent.startswith("RIGHT_") or intent in {"OPEN_RIGHT_HAND", "CLOSE_RIGHT_HAND"}:
        return Command.RIGHT
    if intent.startswith("BOTH_ARM_") or intent in {
        "OPEN_BOTH_HANDS", "CLOSE_BOTH_HANDS", "BILATERAL_REACH", "RETURN_NEUTRAL"
    }:
        return Command.FORWARD
    return Command.STOP


def _evaluate_event(
    event: SignalEvent,
    gate: SafetyGate,
    emergency_stop: bool,
) -> SafetyResult:
    command = _command_for_intent(event.intent)
    remaining = 1.0 - event.confidence
    other_commands = [item for item in Command if item != command]
    probabilities = {item: remaining / len(other_commands) for item in other_commands}
    probabilities[command] = event.confidence
    now = time()
    prediction = Prediction(command=command, probabilities=probabilities, created_at=now)
    context = RobotContext(
        obstacle_distance_m=(
            event.obstacle_distance_m if event.obstacle_distance_m is not None else 5.0
        ),
        emergency_stop=emergency_stop or event.intent == "SAFE_STOP",
        communication_ok=True,
        now=now,
    )
    return gate.evaluate(prediction, context)


def replay_signal(
    sequence: SignalSequence,
    fps: int = 12,
    gate_config: SafetyGateConfig | None = None,
    initial_pose: RobotPose | None = None,
) -> ReplayResult:
    """Replay a recorded command sequence into smooth, bounded 3D arm motion."""
    if not 4 <= fps <= 30:
        raise ValueError("Replay fps must be between 4 and 30")
    gate = SafetyGate(gate_config or SafetyGateConfig())
    initial = initial_pose or neutral_pose()
    start_pose = initial
    target_pose = initial
    transition_start = 0.0
    transition_duration = 0.0
    active_event = -1
    event_rows: list[ReplayEventResult] = []
    frames: list[ReplayFrame] = []
    frame_interval = 1.0 / fps
    duration = max(sequence.duration_s, sequence.events[-1].timestamp_s + 0.75)
    event_index = 0

    def pose_at(timestamp: float) -> RobotPose:
        if transition_duration <= 0:
            return target_pose
        fraction = (timestamp - transition_start) / transition_duration
        return interpolate_pose(start_pose, target_pose, fraction)

    frame_count = int(np.ceil(duration * fps)) + 1
    for frame_number in range(frame_count):
        timestamp = min(frame_number * frame_interval, duration)
        while (
            event_index < len(sequence.events)
            and sequence.events[event_index].timestamp_s <= timestamp + 1e-9
        ):
            event = sequence.events[event_index]
            current_pose = pose_at(event.timestamp_s)
            start_pose = current_pose
            target_pose = current_pose
            transition_start = event.timestamp_s
            active_event = event_index
            safety = _evaluate_event(event, gate, event.intent == "SAFE_STOP")
            permitted = safety.decision != Decision.SAFE_STOP and safety.output_command != Command.STOP
            if permitted:
                target_pose = pose_for_intent(current_pose, event.intent)
            scale = max(safety.speed_scale, 0.1)
            transition_duration = event.duration_s / scale if permitted else 0.0
            changed = target_pose != current_pose
            reason = ", ".join(safety.reasons) if safety.reasons else "no_reason"
            event_rows.append(
                ReplayEventResult(
                    event_index=event_index,
                    timestamp_s=event.timestamp_s,
                    intent=event.intent,
                    true_label=event.true_label,
                    confidence=event.confidence,
                    decision=safety.decision.value,
                    output_command=safety.output_command.value,
                    speed_scale=safety.speed_scale,
                    executed=bool(permitted and changed),
                    reason=reason,
                    note=event.note,
                )
            )
            event_index += 1
        frames.append(
            ReplayFrame(
                time_s=round(timestamp, 4),
                pose=pose_at(timestamp),
                active_event=active_event,
            )
        )

    if frames[-1].time_s < duration:
        frames.append(ReplayFrame(duration, pose_at(duration), active_event))
    return ReplayResult(
        signal_id=sequence.signal_id,
        signal_name=sequence.name,
        source_type=sequence.source_type,
        fps=fps,
        duration_s=duration,
        frames=tuple(frames),
        events=tuple(event_rows),
        initial_pose=initial,
    )
