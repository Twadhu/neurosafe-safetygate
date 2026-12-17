"""Typed, timestamped intent-channel messages shared by simulation and ROS 2.

A channel reading carries decoder probabilities, never motor torque.  Invalid, poor-quality,
old, or future-dated readings must be discarded by the consumer; absence of evidence always
fails closed to HOLD/STOP.  Safety limits are deliberately absent from this schema.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite
from time import time
from types import MappingProxyType

from .models import Command, Prediction

SCHEMA = "neurosafe.intent-channel"
VERSION = 1
CHANNEL_NAMES = ("eeg", "voice", "silent_speech")
COMMAND_ORDER = (
    Command.LEFT,
    Command.RIGHT,
    Command.FORWARD,
    Command.BACK,
    Command.STOP,
)


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def normalise_probabilities(values: Mapping[Command | str, object]) -> dict[Command, float]:
    """Return a complete, normalized five-command vector or reject the reading."""

    if not isinstance(values, Mapping) or not values:
        raise ValueError("probabilities must be a non-empty object")
    converted: dict[Command, float] = {}
    for raw_name, raw_value in values.items():
        try:
            command = raw_name if isinstance(raw_name, Command) else Command(str(raw_name))
        except ValueError as exc:
            raise ValueError(f"unknown intent command: {raw_name}") from exc
        if command in converted:
            raise ValueError(f"duplicate intent command: {command.value}")
        converted[command] = _finite_number(raw_value, "probability")
    if any(value < 0.0 or value > 1.0 for value in converted.values()):
        raise ValueError("probabilities must be in [0, 1]")
    total = sum(converted.values())
    if total <= 1e-12:
        raise ValueError("probabilities must have positive mass")
    if set(converted) == set(COMMAND_ORDER) and abs(total - 1.0) <= 1e-12:
        # Already-normalized schema output must round-trip bit-for-bit; repeated division and
        # residual correction would otherwise move a few float bits on every ingest/export cycle.
        return {command: float(converted[command]) for command in COMMAND_ORDER}
    normalized = {command: converted.get(command, 0.0) / total for command in COMMAND_ORDER}
    normalized[Command.STOP] += 1.0 - sum(normalized.values())
    return normalized


@dataclass(frozen=True)
class ChannelReading:
    """One intent estimate with acquisition provenance and signal quality."""

    channel: str
    probabilities: Mapping[Command | str, object]
    created_at: float = field(default_factory=time)
    sequence: int = 0
    quality: float = 1.0
    valid: bool = True
    source_id: str = "simulation"
    calibration_id: str | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.channel not in CHANNEL_NAMES:
            raise ValueError(f"channel must be one of {CHANNEL_NAMES}")
        object.__setattr__(self, "probabilities", MappingProxyType(normalise_probabilities(self.probabilities)))
        object.__setattr__(self, "created_at", _finite_number(self.created_at, "created_at"))
        object.__setattr__(self, "quality", _finite_number(self.quality, "quality"))
        if not 0.0 <= self.quality <= 1.0:
            raise ValueError("quality must be in [0, 1]")
        if isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if not isinstance(self.valid, bool):
            raise TypeError("valid must be boolean")
        if not isinstance(self.source_id, str) or not self.source_id.strip():
            raise ValueError("source_id must be a non-empty string")
        if self.calibration_id is not None and not isinstance(self.calibration_id, str):
            raise TypeError("calibration_id must be a string or null")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be an object")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def validate_timestamp(self, now: float, future_tolerance_s: float = 0.05) -> None:
        now = _finite_number(now, "now")
        tolerance = _finite_number(future_tolerance_s, "future_tolerance_s")
        if tolerance < 0.0:
            raise ValueError("future_tolerance_s must be non-negative")
        if self.created_at > now + tolerance:
            raise ValueError("channel reading timestamp is in the future")

    def age_s(self, now: float) -> float:
        return max(0.0, _finite_number(now, "now") - self.created_at)

    def brain_probabilities(self) -> dict[Command, float]:
        return dict(self.probabilities)

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": SCHEMA,
            "version": VERSION,
            "channel": self.channel,
            "probabilities": {key.value: float(value) for key, value in self.probabilities.items()},
            "created_at": self.created_at,
            "sequence": self.sequence,
            "quality": self.quality,
            "valid": self.valid,
            "source_id": self.source_id,
            "calibration_id": self.calibration_id,
            "metadata": dict(self.metadata),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_payload(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_payload(cls, payload: object, *, now: float | None = None) -> ChannelReading:
        if not isinstance(payload, dict):
            raise TypeError("channel payload must be a JSON object")
        if payload.get("schema") != SCHEMA or payload.get("version") != VERSION:
            raise ValueError("unsupported channel schema or version")
        try:
            reading = cls(
                channel=payload["channel"],
                probabilities=payload["probabilities"],
                created_at=payload["created_at"],
                sequence=payload["sequence"],
                quality=payload["quality"],
                valid=payload["valid"],
                source_id=payload["source_id"],
                calibration_id=payload.get("calibration_id"),
                metadata=payload.get("metadata", {}),
            )
        except KeyError as exc:
            raise ValueError(f"missing channel field: {exc.args[0]}") from exc
        if now is not None:
            reading.validate_timestamp(now)
        return reading

    @classmethod
    def from_json(cls, data: str, *, now: float | None = None) -> ChannelReading:
        try:
            payload = json.loads(data)
        except (TypeError, ValueError) as exc:
            raise ValueError("channel payload is not valid JSON") from exc
        return cls.from_payload(payload, now=now)


def stop_reading(channel: str, *, now: float | None = None, source_id: str = "simulation") -> ChannelReading:
    """Construct an explicit REST/STOP reading for a source-controlled simulation."""

    return ChannelReading(channel, {Command.STOP: 1.0}, created_at=time() if now is None else now,
                          source_id=source_id)


def prediction_payload(
    prediction: Prediction,
    *,
    sources: tuple[str, ...] | list[str],
    channel_quality: Mapping[str, float] | None = None,
    fusion: str = "streaming_spiking_brain",
) -> dict[str, object]:
    """Serialize a fused Prediction while preserving which sources supported it."""

    if not prediction.valid:
        raise ValueError("cannot serialize an invalid fused prediction")
    source_tuple = tuple(dict.fromkeys(str(source) for source in sources))
    if any(source not in CHANNEL_NAMES for source in source_tuple):
        raise ValueError("unknown fused source")
    return {
        "command": prediction.command.value,
        "probabilities": {key.value: float(value) for key, value in prediction.probabilities.items()},
        "created_at": prediction.created_at,
        "sources": list(source_tuple),
        "channel_quality": dict(channel_quality or {}),
        "fusion": fusion,
    }
