"""Validated prerecorded command-signal formats for the virtual robot."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .kinematics import ARM_DIRECTIONS

SUPPORTED_INTENTS = {
    "HOLD", "REST", "SAFE_STOP", "RETURN_NEUTRAL",
    "OPEN_LEFT_HAND", "OPEN_RIGHT_HAND", "OPEN_BOTH_HANDS",
    "CLOSE_LEFT_HAND", "CLOSE_RIGHT_HAND", "CLOSE_BOTH_HANDS",
    "LEFT_PINCH", "RIGHT_PINCH",
    "LEFT_INDEX_FLEX", "LEFT_MIDDLE_FLEX", "LEFT_RING_FLEX", "LEFT_PINKY_FLEX",
    "RIGHT_INDEX_FLEX", "RIGHT_MIDDLE_FLEX", "RIGHT_RING_FLEX", "RIGHT_PINKY_FLEX",
    "LEFT_THUMB_OPPOSE", "RIGHT_THUMB_OPPOSE",
    "LEFT_ARM_REACH", "RIGHT_ARM_REACH", "BILATERAL_REACH",
    "LEFT_ELBOW_FLEX", "RIGHT_ELBOW_FLEX",
    "LEFT_WRIST_ROTATE", "RIGHT_WRIST_ROTATE",
    "LEFT_WRIST_ROTATE_OUT", "RIGHT_WRIST_ROTATE_OUT",
    "LEFT_ELBOW_EXTEND", "RIGHT_ELBOW_EXTEND",
    *(f"{side}_{action}" for side in ("LEFT", "RIGHT", "BOTH") for action in ARM_DIRECTIONS),
}

ALIASES = {
    "NO_MOVEMENT": "HOLD", "IDLE": "HOLD",
    "LEFT": "CLOSE_LEFT_HAND", "LEFT_FIST": "CLOSE_LEFT_HAND",
    "RIGHT": "CLOSE_RIGHT_HAND", "RIGHT_FIST": "CLOSE_RIGHT_HAND",
    "BOTH_FISTS": "CLOSE_BOTH_HANDS",
    "OPEN_LEFT": "OPEN_LEFT_HAND", "OPEN_RIGHT": "OPEN_RIGHT_HAND",
    "OPEN_BOTH": "OPEN_BOTH_HANDS",
    "CLOSE_LEFT": "CLOSE_LEFT_HAND", "CLOSE_RIGHT": "CLOSE_RIGHT_HAND",
    "CLOSE_BOTH": "CLOSE_BOTH_HANDS", "STOP": "SAFE_STOP",
}


@dataclass(frozen=True)
class SignalEvent:
    timestamp_s: float
    intent: str
    confidence: float = 0.95
    duration_s: float = 0.65
    true_label: str = ""
    note: str = ""
    obstacle_distance_m: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "intent", normalize_intent(self.intent))
        values = (self.timestamp_s, self.confidence, self.duration_s)
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Signal event values must be finite numbers")
        if self.timestamp_s < 0:
            raise ValueError("Signal timestamps cannot be negative")
        if not 0 <= self.confidence <= 1:
            raise ValueError("Signal confidence must be between 0 and 1")
        if self.duration_s <= 0:
            raise ValueError("Signal duration must be greater than zero")
        if self.obstacle_distance_m is not None and (
            not math.isfinite(self.obstacle_distance_m) or self.obstacle_distance_m < 0
        ):
            raise ValueError("Obstacle distance must be a finite non-negative number")


@dataclass(frozen=True)
class SignalSequence:
    signal_id: str
    name: str
    description: str
    source_type: str
    events: tuple[SignalEvent, ...]
    sampling_rate_hz: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.signal_id.strip() or not self.name.strip():
            raise ValueError("Signal id and name are required")
        if not self.events:
            raise ValueError("A signal sequence must contain at least one event")
        if self.sampling_rate_hz <= 0 or not math.isfinite(self.sampling_rate_hz):
            raise ValueError("Sampling rate must be a positive finite number")
        timestamps = [event.timestamp_s for event in self.events]
        if timestamps != sorted(timestamps):
            raise ValueError("Signal events must be sorted by timestamp")
        if len(timestamps) != len(set(timestamps)):
            raise ValueError("Signal events cannot share the same timestamp")

    @property
    def duration_s(self) -> float:
        return max(event.timestamp_s + event.duration_s for event in self.events)


def normalize_intent(value: str) -> str:
    normalized = str(value).strip().upper().replace("-", "_").replace(" ", "_")
    normalized = ALIASES.get(normalized, normalized)
    if normalized not in SUPPORTED_INTENTS:
        allowed = ", ".join(sorted(SUPPORTED_INTENTS))
        raise ValueError(f"Unsupported intent {value!r}. Supported intents: {allowed}")
    return normalized


def sequence_from_dict(payload: dict[str, Any]) -> SignalSequence:
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        raise TypeError("Signal JSON events must be an array")
    events = []
    for index, row in enumerate(raw_events):
        if not isinstance(row, dict):
            raise TypeError(f"Event {index + 1} must be an object")
        timestamp = row.get("timestamp_s", row.get("time_s", row.get("timestamp")))
        intent = row.get("intent", row.get("action", row.get("command")))
        if timestamp is None or intent is None:
            raise ValueError(f"Event {index + 1} needs timestamp_s and intent")
        events.append(
            SignalEvent(
                timestamp_s=float(timestamp),
                intent=str(intent),
                confidence=float(row.get("confidence", row.get("top_score", 0.95))),
                duration_s=float(row.get("duration_s", 0.65)),
                true_label=str(row.get("true_label", row.get("true_cue", ""))),
                note=str(row.get("note", "")),
                obstacle_distance_m=(
                    None if row.get("obstacle_distance_m") in (None, "")
                    else float(row["obstacle_distance_m"])
                ),
            )
        )
    metadata = payload.get("metadata")
    return SignalSequence(
        signal_id=str(payload.get("signal_id", payload.get("id", "imported-signal"))),
        name=str(payload.get("name", "Imported signal")),
        description=str(payload.get("description", "")),
        source_type=str(payload.get("source_type", "user_imported")),
        events=tuple(events),
        sampling_rate_hz=float(payload.get("sampling_rate_hz", 1.0)),
        metadata=dict(metadata) if isinstance(metadata, dict) else {},
    )


def load_signal_json(source: str | Path | bytes) -> SignalSequence:
    if isinstance(source, bytes):
        text = source.decode("utf-8-sig")
    elif isinstance(source, Path):
        text = source.read_text(encoding="utf-8-sig")
    elif isinstance(source, str) and source.lstrip().startswith("{"):
        text = source
    else:
        text = Path(source).read_text(encoding="utf-8-sig")
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise TypeError("Signal JSON root must be an object")
    return sequence_from_dict(payload)


def load_signal_csv(
    source: str | Path | bytes,
    signal_id: str = "imported-csv",
    name: str = "Imported CSV signal",
    source_type: str = "user_imported",
    sampling_rate_hz: float = 1.0,
) -> SignalSequence:
    if isinstance(source, bytes):
        text = source.decode("utf-8-sig")
    elif isinstance(source, Path):
        text = source.read_text(encoding="utf-8-sig")
    elif "\n" in source:
        text = source
    else:
        text = Path(source).read_text(encoding="utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        raise ValueError("CSV file must include a header row")
    events: list[SignalEvent] = []
    first_sample: float | None = None
    last_sample: float | None = None
    previous_timestamp = -1.0
    for index, row in enumerate(reader):
        raw_intent = next(
            (
                row[key]
                for key in (
                    "intent", "action", "replay_action", "three_class_abstention",
                    "predicted_cue", "command",
                )
                if key in row and row[key] not in (None, "")
            ),
            None,
        )
        if raw_intent is None:
            raise ValueError(
                "CSV needs an intent, action, replay_action, three_class_abstention, "
                "predicted_cue, or command column"
            )
        raw_time = next(
            (
                row[key]
                for key in ("timestamp_s", "time_s", "timestamp")
                if key in row and row[key] not in (None, "")
            ),
            None,
        )
        if raw_time is not None:
            timestamp = float(raw_time)
        elif row.get("start_sample") not in (None, ""):
            sample = float(row["start_sample"])
            if first_sample is None:
                first_sample = sample
                last_sample = sample
                timestamp = 0.0
            elif sample >= float(last_sample):
                timestamp = previous_timestamp + (sample - float(last_sample)) / sampling_rate_hz
                last_sample = sample
            else:
                timestamp = previous_timestamp + 1.0
                last_sample = sample
        else:
            timestamp = float(index)
        confidence = row.get("confidence", row.get("top_score", "0.95")) or "0.95"
        duration = row.get("duration_s", "0.65") or "0.65"
        events.append(
            SignalEvent(
                timestamp_s=timestamp,
                intent=str(raw_intent),
                confidence=float(confidence),
                duration_s=float(duration),
                true_label=str(row.get("true_label", row.get("true_cue", "")) or ""),
                note=str(row.get("note", "") or ""),
            )
        )
        previous_timestamp = timestamp
    return SignalSequence(
        signal_id=signal_id,
        name=name,
        description="Imported event sequence from a CSV file.",
        source_type=source_type,
        events=tuple(events),
        sampling_rate_hz=sampling_rate_hz,
        metadata={"format": "csv", "filename": name},
    )


def load_physionet_pilot(
    csv_path: str | Path,
    participant: int,
    policy: str = "three_class_abstention",
    time_compression: float = 1.0,
) -> SignalSequence:
    """Replay offline predictions from one participant in the committed PhysioNet pilot.

    The report contains model outputs, not raw EEG samples. This adapter replays
    recorded prediction decisions and preserves their source labels.
    """
    if policy not in {
        "three_class_abstention", "three_class_argmax",
        "forced_binary_motion", "always_hold",
    }:
        raise ValueError(f"Unsupported PhysioNet replay policy: {policy}")
    if time_compression <= 0:
        raise ValueError("time_compression must be positive")
    rows: list[dict[str, str]] = []
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if int(row["participant"]) == int(participant):
                rows.append(row)
    if not rows:
        raise ValueError(f"No recorded PhysioNet trials found for participant {participant}")
    rows.sort(key=lambda row: (int(row["run"]), int(row["start_sample"])))
    events: list[SignalEvent] = []
    for index, row in enumerate(rows):
        output = row[policy].strip().upper()
        intent = {
            "HOLD": "HOLD",
            "LEFT": "CLOSE_LEFT_HAND",
            "RIGHT": "CLOSE_RIGHT_HAND",
            "REST": "HOLD",
            "LEFT_FIST": "CLOSE_LEFT_HAND",
            "RIGHT_FIST": "CLOSE_RIGHT_HAND",
        }.get(output)
        if intent is None:
            raise ValueError(f"Unknown PhysioNet replay label: {output}")
        events.append(
            SignalEvent(
                timestamp_s=index * 0.62 * time_compression,
                intent=intent,
                confidence=float(row["top_score"]),
                duration_s=0.48,
                true_label=row["true_cue"],
                note=f"Participant {participant}, run {row['run']}, sample {row['start_sample']}",
            )
        )
    return SignalSequence(
        signal_id=f"physionet-s{participant:03d}-{policy}",
        name=f"PhysioNet participant S{participant:03d} · {policy.replace('_', ' ')}",
        description=(
            "Offline EEG-derived prediction replay from the committed 10-participant "
            "steering pilot. It is not a live EEG stream or raw-signal playback."
        ),
        source_type="recorded_eeg_predictions",
        events=tuple(events),
        sampling_rate_hz=160.0,
        metadata={
            "dataset": "PhysioNet EEGMMIDB v1.0.0",
            "participant": participant,
            "policy": policy,
            "source_file": str(csv_path),
            "original_trials": len(rows),
            "time_compression": time_compression,
        },
    )
