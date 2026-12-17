"""Opt-in live EEG acquisition, personal calibration, and fail-closed intent messages.

The live path is separate from recorded EEG replay.  It handles windows of SI-volt samples,
uses externally supplied REST/LEFT/RIGHT cues only for calibration, and never treats an
unlabelled window as REST calibration data.  The synthetic source and decoder exercise the
protocol only; they are not physiological models or evidence of online accuracy.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .eeg_adaptation import RestBaselineAdapter, assess_eeg_window_quality
from .eeg_decision import decide_hierarchical_intent
from .eeg_hierarchical import select_direction_threshold, select_motion_threshold
from .intent_channels import ChannelReading
from .models import Command

CALIBRATION_SCHEMA = "neurosafe.live-eeg-personal-calibration"
CALIBRATION_VERSION = 1
CALIBRATION_CONDITIONS = ("REST", "LEFT", "RIGHT")


class CalibrationState(str, Enum):
    REST_CALIBRATION = "REST_CALIBRATION"
    MOVEMENT_CALIBRATION = "MOVEMENT_CALIBRATION"
    READY = "READY"


@dataclass(frozen=True)
class EEGChunk:
    """One timestamped window, with samples in volts and shape (samples, channels)."""

    samples: np.ndarray
    timestamps: np.ndarray
    channel_names: tuple[str, ...]
    sampling_rate_hz: float
    source_id: str
    condition: str | None = None

    @property
    def created_at(self) -> float:
        return float(self.timestamps[-1])


@dataclass(frozen=True)
class ValidatedEEGChunk:
    chunk: EEGChunk
    quality: Mapping[str, object]


class EEGChunkValidator:
    """Validate acquisition metadata and apply a bounded amplitude/flatline quality screen."""

    def __init__(
        self,
        channel_names: Sequence[str],
        sampling_rate_hz: float,
        *,
        maximum_peak_to_peak_uv: float = 250.0,
        minimum_peak_to_peak_uv: float = 0.5,
        maximum_bad_channel_fraction: float = 0.25,
        future_tolerance_s: float = 0.05,
        maximum_age_s: float | None = None,
    ) -> None:
        self.channel_names = _validate_channel_names(channel_names)
        self.sampling_rate_hz = _finite_positive(sampling_rate_hz, "sampling_rate_hz")
        if not math.isfinite(future_tolerance_s) or future_tolerance_s < 0:
            raise ValueError("future_tolerance_s must be finite and non-negative")
        if maximum_age_s is not None and (not math.isfinite(maximum_age_s) or maximum_age_s <= 0):
            raise ValueError("maximum_age_s must be finite and positive or null")
        self.future_tolerance_s = float(future_tolerance_s)
        self.maximum_age_s = maximum_age_s
        self.quality_limits = {
            "maximum_peak_to_peak_uv": maximum_peak_to_peak_uv,
            "minimum_peak_to_peak_uv": minimum_peak_to_peak_uv,
            "maximum_bad_channel_fraction": maximum_bad_channel_fraction,
        }
        # Validate quality settings at construction rather than on the first live window.
        assess_eeg_window_quality(np.ones((1, 10)) * 1e-6, **self.quality_limits)

    def validate(self, chunk: EEGChunk, *, now: float | None = None) -> ValidatedEEGChunk:
        if not isinstance(chunk, EEGChunk):
            raise TypeError("chunk must be an EEGChunk")
        channels = _validate_channel_names(chunk.channel_names)
        if channels != self.channel_names:
            raise ValueError("EEG channel names or order do not match the configured layout")
        sampling_rate = _finite_positive(chunk.sampling_rate_hz, "sampling_rate_hz")
        if not math.isclose(sampling_rate, self.sampling_rate_hz, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("EEG sampling rate does not match the configured rate")
        if not isinstance(chunk.source_id, str) or not chunk.source_id.strip():
            raise ValueError("source_id must be a non-empty string")
        if chunk.condition is not None:
            condition = _validate_condition(chunk.condition)
            if condition != chunk.condition:
                raise ValueError("condition must be uppercase REST, LEFT, or RIGHT")

        try:
            samples = np.asarray(chunk.samples, dtype=float)
            timestamps = np.asarray(chunk.timestamps, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("EEG samples and timestamps must be numeric arrays") from exc
        if samples.ndim != 2 or samples.shape[1] != len(channels) or samples.shape[0] < 10:
            raise ValueError("samples must have shape (at least 10 samples, configured channels)")
        if timestamps.ndim != 1 or len(timestamps) != samples.shape[0]:
            raise ValueError("timestamps must align one-to-one with EEG samples")
        if not np.isfinite(timestamps).all():
            raise ValueError("timestamps must contain only finite values")
        if len(timestamps) > 1 and not np.all(np.diff(timestamps) > 0):
            raise ValueError("timestamps must be strictly increasing")
        if not np.isfinite(samples).all():
            raise ValueError("samples must contain only finite values")
        if now is not None:
            now = float(now)
            if not math.isfinite(now):
                raise ValueError("now must be finite")
            if timestamps[-1] > now + self.future_tolerance_s:
                raise ValueError("EEG window timestamp is in the future")
            if self.maximum_age_s is not None and now - timestamps[-1] > self.maximum_age_s:
                raise ValueError("EEG window is stale")

        quality = assess_eeg_window_quality(samples.T, **self.quality_limits)
        return ValidatedEEGChunk(chunk=chunk, quality=quality)


class EEGSource(ABC):
    """Abstract pull source. Importing a source never imports a vendor SDK."""

    channel_names: tuple[str, ...]
    sampling_rate_hz: float
    source_id: str

    def open(self) -> None:
        """Acquire resources; sources that need no setup may do nothing."""

    @abstractmethod
    def read(self, timeout_s: float = 0.0) -> EEGChunk | None:
        """Return the next window, or None when no complete window is available."""

    def read_chunk(self, timeout_s: float = 0.0) -> EEGChunk | None:
        return self.read(timeout_s)

    def close(self) -> None:
        """Release resources; the default source has nothing to release."""


class SimulatedLiveEEGSource(EEGSource):
    """Deterministic synthetic windows with an explicit calibration-cue schedule."""

    def __init__(
        self,
        *,
        channel_names: Sequence[str] = ("C3", "C4"),
        sampling_rate_hz: float = 128.0,
        chunk_size: int = 128,
        seed: int = 7,
        start_time: float = 0.0,
        rest_chunks: int = 8,
        movement_chunks_per_class: int = 4,
        amplitude_uv: float = 10.0,
    ) -> None:
        self.channel_names = _validate_channel_names(channel_names)
        self.sampling_rate_hz = _finite_positive(sampling_rate_hz, "sampling_rate_hz")
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 10:
            raise ValueError("chunk_size must be an integer of at least 10")
        if rest_chunks < 1 or movement_chunks_per_class < 1:
            raise ValueError("calibration schedule lengths must be positive")
        if not math.isfinite(start_time) or not math.isfinite(amplitude_uv) or amplitude_uv <= 0:
            raise ValueError("start_time must be finite and amplitude_uv finite and positive")
        self.chunk_size = chunk_size
        self.start_time = float(start_time)
        self.rest_chunks = int(rest_chunks)
        self.movement_chunks_per_class = int(movement_chunks_per_class)
        self.amplitude_uv = float(amplitude_uv)
        self.source_id = "simulated-live-eeg"
        self._random = np.random.default_rng(seed)
        self._index = 0

    def _condition(self, index: int) -> str:
        if index < self.rest_chunks:
            return "REST"
        movement_index = index - self.rest_chunks
        calibration_movement = 2 * self.movement_chunks_per_class
        if movement_index < calibration_movement:
            return "LEFT" if movement_index < self.movement_chunks_per_class else "RIGHT"
        return ("REST", "LEFT", "RIGHT")[(movement_index - calibration_movement) % 3]

    def read(self, timeout_s: float = 0.0) -> EEGChunk:
        del timeout_s
        index = self._index
        self._index += 1
        condition = self._condition(index)
        sample_numbers = index * self.chunk_size + np.arange(self.chunk_size)
        timestamps = self.start_time + sample_numbers / self.sampling_rate_hz
        seconds = sample_numbers / self.sampling_rate_hz
        samples = np.empty((self.chunk_size, len(self.channel_names)), dtype=float)
        for channel, _name in enumerate(self.channel_names):
            base = np.sin(2 * np.pi * 10.0 * seconds + channel * 0.17)
            base += 0.25 * np.sin(2 * np.pi * 22.0 * seconds + channel * 0.31)
            gain = 1.0 if condition == "REST" else 1.8
            upper_name = self.channel_names[channel].upper()
            if condition == "LEFT" and upper_name == "C3":
                gain *= 0.45
            if condition == "RIGHT" and upper_name == "C4":
                gain *= 0.45
            noise = self._random.normal(0.0, 0.03, self.chunk_size)
            samples[:, channel] = self.amplitude_uv * 1e-6 * (gain * base + noise)
        return EEGChunk(
            samples=samples,
            timestamps=timestamps,
            channel_names=self.channel_names,
            sampling_rate_hz=self.sampling_rate_hz,
            source_id=self.source_id,
            condition=condition,
        )


class LSLEEGSource(EEGSource):
    """Optional Lab Streaming Layer source; pylsl is imported only by open()."""

    def __init__(
        self,
        *,
        stream_name: str | None = None,
        stream_type: str = "EEG",
        resolve_timeout_s: float = 5.0,
        chunk_size: int = 128,
    ) -> None:
        if not stream_type.strip() or (stream_name is not None and not stream_name.strip()):
            raise ValueError("LSL stream type/name must be non-empty")
        if resolve_timeout_s <= 0 or not math.isfinite(resolve_timeout_s):
            raise ValueError("resolve_timeout_s must be finite and positive")
        if chunk_size < 10:
            raise ValueError("chunk_size must be at least 10")
        self.stream_name = stream_name
        self.stream_type = stream_type
        self.resolve_timeout_s = float(resolve_timeout_s)
        self.chunk_size = int(chunk_size)
        self.channel_names = ()
        self.sampling_rate_hz = 0.0
        self.source_id = "lsl-live-eeg"
        self._pylsl = None
        self._inlet = None

    def open(self) -> None:
        if self._inlet is not None:
            return
        try:
            import pylsl
        except ImportError as exc:
            raise RuntimeError(
                "Real LSL input requires the optional 'pylsl' package; simulated mode does not"
            ) from exc
        if self.stream_name is not None:
            streams = pylsl.resolve_byprop("name", self.stream_name, timeout=self.resolve_timeout_s)
        else:
            streams = pylsl.resolve_byprop("type", self.stream_type, timeout=self.resolve_timeout_s)
        if not streams:
            raise RuntimeError("No matching LSL EEG stream was found")
        inlet = pylsl.StreamInlet(streams[0])
        info = inlet.info()
        channel_count = int(info.channel_count())
        sampling_rate = float(info.nominal_srate())
        if channel_count < 1 or not math.isfinite(sampling_rate) or sampling_rate <= 0:
            raise RuntimeError(
                "LSL stream must declare channels and a finite nominal sampling rate"
            )
        labels: list[str] = []
        channels_node = info.desc().child("channels")
        channel_node = channels_node.child("channel")
        for _ in range(channel_count):
            if channel_node.empty():
                break
            label = channel_node.child_value("label")
            labels.append(label.strip() if label else "")
            channel_node = channel_node.next_sibling("channel")
        if len(labels) != channel_count or any(not label for label in labels):
            labels = [f"EEG_{index + 1}" for index in range(channel_count)]
        self.channel_names = _validate_channel_names(labels)
        self.sampling_rate_hz = sampling_rate
        self._pylsl = pylsl
        self._inlet = inlet

    def read(self, timeout_s: float = 0.0) -> EEGChunk | None:
        if timeout_s < 0 or not math.isfinite(timeout_s):
            raise ValueError("timeout_s must be finite and non-negative")
        self.open()
        assert self._inlet is not None and self._pylsl is not None
        samples, timestamps = self._inlet.pull_chunk(timeout=timeout_s, max_samples=self.chunk_size)
        if not samples:
            return None
        # LSL timestamps use its monotonic clock. Translate the window end to the wall clock
        # required by ChannelReading without retaining the raw data after this call returns.
        clock_offset = time.time() - self._pylsl.local_clock()
        wall_timestamps = np.asarray(timestamps, dtype=float) + clock_offset
        return EEGChunk(
            samples=np.asarray(samples, dtype=float),
            timestamps=wall_timestamps,
            channel_names=self.channel_names,
            sampling_rate_hz=self.sampling_rate_hz,
            source_id=self.source_id,
        )

    def close(self) -> None:
        inlet, self._inlet = self._inlet, None
        if inlet is not None and hasattr(inlet, "close_stream"):
            inlet.close_stream()


def _finite_positive(value: object, name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be finite and positive")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be finite and positive") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _validate_channel_names(names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)):
        raise TypeError("channel_names must be a sequence of unique names")
    result = tuple(names)
    if not result or any(not isinstance(name, str) or not name.strip() for name in result):
        raise TypeError("channel_names must contain non-empty strings")
    if len({name.casefold() for name in result}) != len(result):
        raise ValueError("channel_names must be unique")
    return result


def _validate_condition(condition: object) -> str:
    if condition not in CALIBRATION_CONDITIONS:
        raise ValueError("condition must be REST, LEFT, RIGHT, or None")
    return str(condition)


def log_variance_features(samples: np.ndarray) -> np.ndarray:
    """Small default feature interface: one log-variance per channel."""

    values = np.asarray(samples, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("samples must be a non-empty (samples, channels) matrix")
    if not np.isfinite(values).all():
        raise ValueError("samples must contain only finite values")
    return np.log(np.var(values, axis=0) + 1e-20)


@runtime_checkable
class EEGDecoder(Protocol):
    """General calibrated-decoder interface returning REST/LEFT/RIGHT probabilities."""

    def decode(self, features: np.ndarray) -> Mapping[str, float]: ...


def _class_name(value: object) -> str:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        names = {0: "REST", 1: "LEFT", 2: "RIGHT"}
        if int(value) in names:
            return names[int(value)]
    name = str(value).upper()
    if name in ("HOLD", "STOP"):
        return "REST"
    if name in CALIBRATION_CONDITIONS:
        return name
    raise ValueError(f"unsupported EEG decoder class: {value}")


def _probability_mapping(values: object, classes: Sequence[object]) -> dict[str, float]:
    if isinstance(values, Mapping):
        if len(values) != len(classes):
            raise ValueError("decoder probabilities must contain REST, LEFT, and RIGHT")
        raw = dict(values)
    else:
        array = np.asarray(values, dtype=float)
        if array.shape == (1, len(classes)):
            array = array[0]
        if array.shape != (len(classes),):
            raise ValueError("decoder probability output does not match its classes")
        raw = dict(zip(classes, array.tolist(), strict=True))
    converted: dict[str, float] = {}
    for raw_name, raw_value in raw.items():
        name = _class_name(raw_name)
        if name in converted:
            raise ValueError("decoder returned duplicate EEG classes")
        if isinstance(raw_value, (bool, np.bool_)):
            raise TypeError("decoder probabilities must be finite numbers")
        try:
            probability = float(raw_value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("decoder probabilities must be finite numbers") from exc
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            raise ValueError("decoder probabilities must be finite values in [0, 1]")
        converted[name] = probability
    if set(converted) != set(CALIBRATION_CONDITIONS):
        raise ValueError("decoder probabilities must contain REST, LEFT, and RIGHT")
    total = sum(converted.values())
    if total <= 1e-12:
        raise ValueError("decoder probabilities must have positive mass")
    return {name: converted[name] / total for name in CALIBRATION_CONDITIONS}


class SklearnEEGDecoder:
    """Adapt an already fitted three-class sklearn-style pipeline without retraining it."""

    def __init__(self, model: object, *, classes: Sequence[object] | None = None) -> None:
        model_classes = getattr(model, "classes_", None)
        selected = model_classes if classes is None else classes
        if selected is None or len(selected) != 3:
            raise ValueError("a fitted decoder must declare exactly REST, LEFT, and RIGHT classes")
        self.classes_ = tuple(selected)
        if {_class_name(value) for value in self.classes_} != set(CALIBRATION_CONDITIONS):
            raise ValueError("a fitted decoder must declare exactly REST, LEFT, and RIGHT classes")
        self.model = model

    def decode(self, features: np.ndarray) -> Mapping[str, float]:
        values = np.asarray(features, dtype=float)
        if values.ndim == 1:
            values = values[None, :]
        if values.ndim != 2 or len(values) != 1:
            raise ValueError("live decoding expects one feature vector")
        return _probability_mapping(self.model.predict_proba(values), self.classes_)


class SimulatedLiveEEGDecoder:
    """Synthetic protocol decoder, deliberately not a physiological performance model."""

    @staticmethod
    def _sigmoid(value: float) -> float:
        return float(1.0 / (1.0 + math.exp(-float(np.clip(value, -40.0, 40.0)))))

    def decode(self, features: np.ndarray) -> Mapping[str, float]:
        values = np.asarray(features, dtype=float)
        if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
            raise ValueError("simulated decoder expects at least two finite features")
        motion = self._sigmoid(1.5 * float(np.mean(values)))
        left_score = self._sigmoid(1.5 * float(values[1] - values[0]))
        return {
            "REST": 1.0 - motion,
            "LEFT": motion * left_score,
            "RIGHT": motion * (1.0 - left_score),
        }


def _decode_one(decoder: object, features: np.ndarray) -> dict[str, float]:
    if hasattr(decoder, "decode"):
        values = decoder.decode(features)
        classes = tuple(CALIBRATION_CONDITIONS)
    elif hasattr(decoder, "predict_proba"):
        values_array = np.asarray(features, dtype=float)
        if values_array.ndim == 1:
            values_array = values_array[None, :]
        classes = getattr(decoder, "classes_", CALIBRATION_CONDITIONS)
        values = decoder.predict_proba(values_array)
    else:
        raise ValueError("decoder must implement decode() or predict_proba()")
    return _probability_mapping(values, classes)


def _decoder_name(decoder: object) -> str:
    decoder_type = type(decoder)
    return f"{decoder_type.__module__}.{decoder_type.__qualname__}"[:160]


@dataclass(frozen=True)
class PersonalCalibration:
    """Versioned aggregate-only calibration artifact; no epochs, timestamps, or probabilities."""

    calibration_id: str
    channel_names: tuple[str, ...]
    sampling_rate_hz: float
    decoder_id: str
    feature_profile: str
    rest_center: tuple[float, ...]
    rest_scale: tuple[float, ...]
    motion_threshold: float
    direction_threshold: float
    rest_window_count: int
    left_window_count: int
    right_window_count: int
    quality_rejected_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "channel_names", _validate_channel_names(self.channel_names))
        object.__setattr__(
            self, "sampling_rate_hz", _finite_positive(self.sampling_rate_hz, "sampling_rate_hz")
        )
        if not self.calibration_id or not isinstance(self.calibration_id, str):
            raise ValueError("calibration_id must be a non-empty string")
        if not self.decoder_id.strip() or not self.feature_profile.strip():
            raise ValueError("decoder_id and feature_profile must be non-empty")
        center = np.asarray(self.rest_center, dtype=float)
        scale = np.asarray(self.rest_scale, dtype=float)
        if center.ndim != 1 or not len(center) or scale.shape != center.shape:
            raise ValueError("rest_center and rest_scale must be non-empty aligned vectors")
        if not np.isfinite(center).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("rest centers must be finite and scales finite and positive")
        if not 0 <= self.motion_threshold <= 1.01:
            raise ValueError("motion_threshold must be in [0, 1.01]")
        if not 0 <= self.direction_threshold <= 1.01:
            raise ValueError("direction_threshold must be in [0, 1.01]")
        counts = (
            self.rest_window_count,
            self.left_window_count,
            self.right_window_count,
            self.quality_rejected_count,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts
        ):
            raise ValueError("calibration counts must be non-negative integers")
        if min(counts[:3]) < 1:
            raise ValueError("calibration must include REST, LEFT, and RIGHT windows")

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": CALIBRATION_SCHEMA,
            "version": CALIBRATION_VERSION,
            "calibration_id": self.calibration_id,
            "channel_names": list(self.channel_names),
            "sampling_rate_hz": self.sampling_rate_hz,
            "decoder_id": self.decoder_id,
            "feature_profile": self.feature_profile,
            "rest_center": list(self.rest_center),
            "rest_scale": list(self.rest_scale),
            "motion_threshold": self.motion_threshold,
            "direction_threshold": self.direction_threshold,
            "metrics": {
                "rest_window_count": self.rest_window_count,
                "left_window_count": self.left_window_count,
                "right_window_count": self.right_window_count,
                "quality_rejected_count": self.quality_rejected_count,
            },
        }

    @classmethod
    def from_payload(cls, payload: object) -> PersonalCalibration:
        required = {
            "schema",
            "version",
            "calibration_id",
            "channel_names",
            "sampling_rate_hz",
            "decoder_id",
            "feature_profile",
            "rest_center",
            "rest_scale",
            "motion_threshold",
            "direction_threshold",
            "metrics",
        }
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError("unsupported or invalid personal calibration artifact")
        if payload["schema"] != CALIBRATION_SCHEMA or payload["version"] != CALIBRATION_VERSION:
            raise ValueError("unsupported personal calibration schema or version")
        metrics = payload["metrics"]
        metric_names = {
            "rest_window_count",
            "left_window_count",
            "right_window_count",
            "quality_rejected_count",
        }
        if not isinstance(metrics, dict) or set(metrics) != metric_names:
            raise ValueError("personal calibration metrics are invalid")
        try:
            return cls(
                calibration_id=payload["calibration_id"],
                channel_names=tuple(payload["channel_names"]),
                sampling_rate_hz=payload["sampling_rate_hz"],
                decoder_id=payload["decoder_id"],
                feature_profile=payload["feature_profile"],
                rest_center=tuple(payload["rest_center"]),
                rest_scale=tuple(payload["rest_scale"]),
                motion_threshold=payload["motion_threshold"],
                direction_threshold=payload["direction_threshold"],
                rest_window_count=metrics["rest_window_count"],
                left_window_count=metrics["left_window_count"],
                right_window_count=metrics["right_window_count"],
                quality_rejected_count=metrics["quality_rejected_count"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("personal calibration artifact is invalid") from exc

    @classmethod
    def load(cls, path: str | Path) -> PersonalCalibration:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not load personal calibration: {exc}") from exc
        return cls.from_payload(payload)

    def save(self, path: str | Path) -> Path:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self.to_payload(), stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.chmod(temporary, 0o600)
        os.replace(temporary, destination)
        return destination


class LiveEEGConverter:
    """Run REST calibration, movement calibration, then selective live decoding.

    Calibration cues are explicit external labels, not decoder predictions.  All pre-READY and
    rejected windows produce invalid STOP readings so downstream freshness logic fails closed.
    A READY abstention is a valid STOP reading.  No movement is emitted before both phases end.
    """

    def __init__(
        self,
        *,
        channel_names: Sequence[str],
        sampling_rate_hz: float,
        decoder: object,
        feature_extractor: Callable[[np.ndarray], np.ndarray] = log_variance_features,
        feature_profile: str = "log_variance_v1",
        minimum_rest_windows: int = 8,
        minimum_movement_windows_per_class: int = 4,
        maximum_false_motion_rate: float = 0.10,
        maximum_wrong_direction_rate: float = 0.20,
        validator: EEGChunkValidator | None = None,
        calibration_path: str | Path | None = None,
        calibration: PersonalCalibration | None = None,
    ) -> None:
        if minimum_rest_windows < 3:
            raise ValueError("minimum_rest_windows must be at least 3")
        if minimum_movement_windows_per_class < 1:
            raise ValueError("minimum_movement_windows_per_class must be positive")
        self.channel_names = _validate_channel_names(channel_names)
        self.sampling_rate_hz = _finite_positive(sampling_rate_hz, "sampling_rate_hz")
        self.decoder = decoder
        self.feature_extractor = feature_extractor
        if not feature_profile.strip():
            raise ValueError("feature_profile must be non-empty")
        self.feature_profile = feature_profile
        self.minimum_rest_windows = int(minimum_rest_windows)
        self.minimum_movement_windows_per_class = int(minimum_movement_windows_per_class)
        self.maximum_false_motion_rate = float(maximum_false_motion_rate)
        self.maximum_wrong_direction_rate = float(maximum_wrong_direction_rate)
        if not 0 <= self.maximum_false_motion_rate <= 1:
            raise ValueError("maximum_false_motion_rate must be in [0, 1]")
        if not 0 <= self.maximum_wrong_direction_rate <= 1:
            raise ValueError("maximum_wrong_direction_rate must be in [0, 1]")
        self.validator = validator or EEGChunkValidator(self.channel_names, self.sampling_rate_hz)
        if self.validator.channel_names != self.channel_names or not math.isclose(
            self.validator.sampling_rate_hz, self.sampling_rate_hz
        ):
            raise ValueError("validator and converter acquisition settings must match")
        self.calibration_path = Path(calibration_path) if calibration_path else None
        self._adapter = RestBaselineAdapter(minimum_rest_trials=self.minimum_rest_windows)
        self._calibration: PersonalCalibration | None = None
        self._rest_features: list[np.ndarray] = []
        self._movement_probabilities: list[dict[str, float]] = []
        self._movement_labels: list[int] = []
        self._rest_probabilities: list[dict[str, float]] = []
        self._quality_rejected_count = 0
        self._sequence = 0
        self._last_timestamp: float | None = None
        self._state = CalibrationState.REST_CALIBRATION
        if calibration is not None:
            self._load_calibration(calibration)

    @property
    def state(self) -> CalibrationState:
        return self._state

    @property
    def calibration(self) -> PersonalCalibration | None:
        return self._calibration

    @property
    def status(self) -> dict[str, object]:
        return {
            "state": self._state.value,
            "rest_windows": len(self._rest_features),
            "left_windows": self._movement_labels.count(1),
            "right_windows": self._movement_labels.count(2),
            "quality_rejected_count": self._quality_rejected_count,
            "calibration_id": self._calibration.calibration_id if self._calibration else None,
            "recalibration_required": self._adapter.recalibration_required,
        }

    def _load_calibration(self, calibration: PersonalCalibration) -> None:
        if not isinstance(calibration, PersonalCalibration):
            raise TypeError("calibration must be a PersonalCalibration")
        if calibration.channel_names != self.channel_names or not math.isclose(
            calibration.sampling_rate_hz, self.sampling_rate_hz, rel_tol=1e-6, abs_tol=1e-9
        ):
            raise ValueError("personal calibration acquisition settings do not match")
        if calibration.decoder_id != _decoder_name(self.decoder):
            raise ValueError("personal calibration belongs to a different decoder interface")
        if calibration.feature_profile != self.feature_profile:
            raise ValueError("personal calibration belongs to a different feature profile")
        center = np.asarray(calibration.rest_center, dtype=float)
        scale = np.asarray(calibration.rest_scale, dtype=float)
        self._adapter.center_ = center.copy()
        self._adapter.initial_center_ = center.copy()
        self._adapter.scale_ = scale.copy()
        self._calibration = calibration
        self._state = CalibrationState.READY

    def reset_calibration(self) -> None:
        """Discard transient calibration data and return to the mandatory REST phase."""

        self._adapter = RestBaselineAdapter(minimum_rest_trials=self.minimum_rest_windows)
        self._rest_features.clear()
        self._movement_probabilities.clear()
        self._movement_labels.clear()
        self._rest_probabilities.clear()
        self._calibration = None
        self._state = CalibrationState.REST_CALIBRATION

    def _quality_value(self, quality: Mapping[str, object] | None) -> float:
        if quality is None:
            return 0.0
        fraction = quality.get("bad_channel_fraction", 1.0)
        return float(np.clip(1.0 - float(fraction), 0.0, 1.0))

    def stop_reading(
        self,
        reason: str,
        *,
        created_at: float | None = None,
        source_id: str = "live-eeg",
        quality: float = 0.0,
        quality_reason: str = "not_available",
        valid: bool = False,
    ) -> ChannelReading:
        metadata = {
            "state": self._state.value,
            "reason": reason,
            "quality_reason": quality_reason,
            "rest_windows": len(self._rest_features),
            "left_windows": self._movement_labels.count(1),
            "right_windows": self._movement_labels.count(2),
        }
        reading = ChannelReading(
            channel="eeg",
            probabilities={Command.STOP: 1.0},
            created_at=time.time() if created_at is None else created_at,
            sequence=self._sequence,
            quality=float(np.clip(quality, 0.0, 1.0)),
            valid=valid,
            source_id=source_id,
            calibration_id=self._calibration.calibration_id if self._calibration else None,
            metadata=metadata,
        )
        self._sequence += 1
        return reading

    def _calibration_hold(
        self, chunk: EEGChunk, quality: Mapping[str, object], reason: str
    ) -> ChannelReading:
        return self.stop_reading(
            reason,
            created_at=chunk.created_at,
            source_id=chunk.source_id,
            quality=self._quality_value(quality),
            quality_reason=str(quality.get("signal_quality_reason", "unknown")),
        )

    def _features(self, chunk: EEGChunk) -> np.ndarray:
        features = np.asarray(self.feature_extractor(np.asarray(chunk.samples)), dtype=float)
        if features.ndim == 2 and features.shape[0] == 1:
            features = features[0]
        if features.ndim != 1 or not len(features) or not np.isfinite(features).all():
            raise ValueError("feature_extractor must return one non-empty finite vector")
        return features

    def _finish_rest_calibration(self) -> None:
        rest = np.stack(self._rest_features)
        self._adapter.fit(rest)
        normalized = self._adapter.transform(rest)
        # Probabilities are used transiently for threshold calibration and never persisted.
        self._rest_probabilities = [_decode_one(self.decoder, feature) for feature in normalized]
        self._state = CalibrationState.MOVEMENT_CALIBRATION

    def _make_calibration(self) -> PersonalCalibration:
        center = self._adapter.center_
        scale = self._adapter.scale_
        if center is None or scale is None:
            raise RuntimeError("REST calibration is not fitted")
        core = {
            "schema": CALIBRATION_SCHEMA,
            "version": CALIBRATION_VERSION,
            "channel_names": list(self.channel_names),
            "sampling_rate_hz": self.sampling_rate_hz,
            "decoder_id": _decoder_name(self.decoder),
            "feature_profile": self.feature_profile,
            "rest_center": [float(value) for value in center],
            "rest_scale": [float(value) for value in scale],
            "motion_threshold": self._motion_threshold,
            "direction_threshold": self._direction_threshold,
            "metrics": {
                "rest_window_count": len(self._rest_features),
                "left_window_count": self._movement_labels.count(1),
                "right_window_count": self._movement_labels.count(2),
                "quality_rejected_count": self._quality_rejected_count,
            },
        }
        digest = hashlib.sha256(
            json.dumps(core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()[:24]
        return PersonalCalibration(
            calibration_id=f"eegcal-{digest}",
            channel_names=self.channel_names,
            sampling_rate_hz=self.sampling_rate_hz,
            decoder_id=str(core["decoder_id"]),
            feature_profile=self.feature_profile,
            rest_center=tuple(float(value) for value in center),
            rest_scale=tuple(float(value) for value in scale),
            motion_threshold=self._motion_threshold,
            direction_threshold=self._direction_threshold,
            rest_window_count=len(self._rest_features),
            left_window_count=self._movement_labels.count(1),
            right_window_count=self._movement_labels.count(2),
            quality_rejected_count=self._quality_rejected_count,
        )

    def _finish_movement_calibration(self) -> None:
        rest = self._rest_probabilities
        movement = self._movement_probabilities
        all_probabilities = rest + movement
        labels = np.asarray([0] * len(rest) + self._movement_labels, dtype=int)
        groups = np.zeros(len(labels), dtype=int)
        motion = np.asarray([row["LEFT"] + row["RIGHT"] for row in all_probabilities], dtype=float)
        direction_rows = []
        for row in movement:
            mass = row["LEFT"] + row["RIGHT"]
            if mass <= 1e-12:
                raise ValueError("movement calibration requires non-zero direction mass")
            direction_rows.append([row["LEFT"] / mass, row["RIGHT"] / mass])
        self._motion_threshold = select_motion_threshold(
            labels,
            motion,
            groups,
            maximum_false_motion_rate=self.maximum_false_motion_rate,
        )
        self._direction_threshold = select_direction_threshold(
            np.asarray(self._movement_labels, dtype=int),
            np.asarray(direction_rows, dtype=float),
            np.zeros(len(movement), dtype=int),
            maximum_wrong_direction_rate=self.maximum_wrong_direction_rate,
        )
        calibration = self._make_calibration()
        if self.calibration_path is not None:
            calibration.save(self.calibration_path)
        self._calibration = calibration
        self._state = CalibrationState.READY

    def process_chunk(
        self,
        chunk: EEGChunk,
        *,
        condition: str | None = None,
        now: float | None = None,
    ) -> ChannelReading:
        """Consume one window; acquisition/decoder failures abstain instead of moving."""

        if condition is not None:
            condition = _validate_condition(condition)
        try:
            validated = self.validator.validate(chunk, now=now)
            if self._last_timestamp is not None and chunk.timestamps[0] <= self._last_timestamp:
                raise ValueError(
                    "EEG windows must have strictly increasing, non-overlapping timestamps"
                )
            self._last_timestamp = float(chunk.timestamps[-1])
        except (TypeError, ValueError, OverflowError) as exc:
            return self.stop_reading(
                "invalid_eeg_window",
                created_at=time.time() if now is None else now,
                quality_reason=str(exc)[:160],
            )

        quality = validated.quality
        selected_condition = condition if condition is not None else chunk.condition
        if selected_condition is not None:
            try:
                selected_condition = _validate_condition(selected_condition)
            except ValueError:
                return self._calibration_hold(chunk, quality, "invalid_calibration_condition")
        if not quality["signal_quality_ok"]:
            self._quality_rejected_count += 1
            return self._calibration_hold(chunk, quality, "signal_quality_rejected")

        if self._state == CalibrationState.REST_CALIBRATION:
            if selected_condition != "REST":
                return self._calibration_hold(chunk, quality, "rest_calibration_incomplete")
            try:
                self._rest_features.append(self._features(chunk))
                if len(self._rest_features) >= self.minimum_rest_windows:
                    self._finish_rest_calibration()
            except (TypeError, ValueError, RuntimeError, OverflowError):
                if len(self._rest_features) == self.minimum_rest_windows:
                    self._rest_features.pop()
                return self._calibration_hold(
                    chunk, quality, "calibration_feature_or_decoder_rejected"
                )
            reason = (
                "rest_calibration_complete"
                if self._state == CalibrationState.MOVEMENT_CALIBRATION
                else "rest_calibration_in_progress"
            )
            return self._calibration_hold(chunk, quality, reason)

        if self._state == CalibrationState.MOVEMENT_CALIBRATION:
            if selected_condition not in ("LEFT", "RIGHT"):
                return self._calibration_hold(chunk, quality, "movement_calibration_requires_cue")
            try:
                feature = self._adapter.transform(self._features(chunk))
                probabilities = _decode_one(self.decoder, feature)
            except (TypeError, ValueError, RuntimeError, OverflowError):
                return self._calibration_hold(
                    chunk, quality, "calibration_feature_or_decoder_rejected"
                )
            self._movement_probabilities.append(probabilities)
            self._movement_labels.append(1 if selected_condition == "LEFT" else 2)
            enough = (
                self._movement_labels.count(1) >= self.minimum_movement_windows_per_class
                and self._movement_labels.count(2) >= self.minimum_movement_windows_per_class
            )
            if enough:
                try:
                    self._finish_movement_calibration()
                except (TypeError, ValueError, RuntimeError, OverflowError):
                    self._movement_probabilities.pop()
                    self._movement_labels.pop()
                    return self._calibration_hold(chunk, quality, "movement_calibration_rejected")
            return self._calibration_hold(
                chunk,
                quality,
                "movement_calibration_complete"
                if self._state == CalibrationState.READY
                else "movement_calibration_in_progress",
            )

        if self._adapter.recalibration_required:
            return self._calibration_hold(chunk, quality, "baseline_recalibration_required")
        try:
            raw_feature = self._features(chunk)
            feature = self._adapter.transform(raw_feature)
            probabilities = _decode_one(self.decoder, feature)
        except (TypeError, ValueError, RuntimeError, OverflowError):
            return self._calibration_hold(chunk, quality, "live_feature_or_decoder_rejected")
        assert self._calibration is not None
        motion = probabilities["LEFT"] + probabilities["RIGHT"]
        direction_mass = motion
        if direction_mass <= 1e-12:
            return self._calibration_hold(chunk, quality, "direction_probability_unavailable")
        direction = [probabilities["LEFT"] / motion, probabilities["RIGHT"] / motion]
        decision = decide_hierarchical_intent(
            motion,
            direction,
            motion_threshold=self._calibration.motion_threshold,
            direction_threshold=self._calibration.direction_threshold,
            signal_quality_ok=True,
            recalibration_required=self._adapter.recalibration_required,
        )
        if selected_condition == "REST":
            # Only an externally confirmed REST window can move the bounded online baseline.
            self._adapter.observe_rest(raw_feature, confirmed_rest=True, quality_ok=True)
        if decision.action == "HOLD":
            return self.stop_reading(
                decision.reason,
                created_at=chunk.created_at,
                source_id=chunk.source_id,
                quality=self._quality_value(quality),
                quality_reason=str(quality["signal_quality_reason"]),
                valid=True,
            )
        command = Command.LEFT if decision.action == "LEFT" else Command.RIGHT
        reading = ChannelReading(
            channel="eeg",
            probabilities={
                Command.STOP: probabilities["REST"],
                Command.LEFT: probabilities["LEFT"] if command == Command.LEFT else 0.0,
                Command.RIGHT: probabilities["RIGHT"] if command == Command.RIGHT else 0.0,
            },
            created_at=chunk.created_at,
            sequence=self._sequence,
            quality=self._quality_value(quality),
            valid=True,
            source_id=chunk.source_id,
            calibration_id=self._calibration.calibration_id,
            metadata={
                "state": self._state.value,
                "reason": decision.reason,
                "quality_reason": str(quality["signal_quality_reason"]),
                "motion_probability": motion,
                "direction_confidence": decision.direction_confidence,
            },
        )
        self._sequence += 1
        return reading

    process = process_chunk


LiveEEGSession = LiveEEGConverter
