"""Fail-closed silent-speech intent from windowed throat/jaw surface EMG.

The simulated decoder only follows an explicit cue: it is not a speech recogniser and its
confidence is not an accuracy claim.  The feature-threshold decoder is a deliberately small,
person-specific calibration baseline.  Its scores are heuristic decision weights, not validated
clinical or research probabilities.  No function in this module actuates a robot.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from time import time
from typing import Protocol, runtime_checkable

import numpy as np

from .intent_channels import CHANNEL_NAMES, ChannelReading
from .models import Command

SILENT_SPEECH_CHANNEL = "silent_speech"
DEFAULT_SAMPLING_RATE_HZ = 1000.0
DEFAULT_CHANNELS = 2
DEFAULT_WINDOW_SAMPLES = 500
MINIMUM_SAMPLING_RATE_HZ = 100.0
CALIBRATION_SCHEMA = "neurosafe.silent-speech-emg-calibration"
CALIBRATION_VERSION = 1


def _command(value: Command | str) -> Command:
    try:
        return value if isinstance(value, Command) else Command(str(value))
    except ValueError as exc:
        raise ValueError(f"unknown silent-speech command: {value}") from exc


def _emg_array(samples: object) -> np.ndarray:
    try:
        return np.asarray(samples, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("EMG samples must be a rectangular numeric array") from exc


def window_emg(
    samples: object,
    window_samples: int = DEFAULT_WINDOW_SAMPLES,
    hop_samples: int | None = None,
) -> np.ndarray:
    """Return complete ``(window, channel, sample)`` windows; drop an incomplete tail.

    Input layout is deliberately strict: ``(channels, samples)``.  Keeping the channel axis
    explicit prevents a one-channel recording from being mistaken for many one-sample channels.
    Finite-value and electrode-quality screening is performed by :func:`assess_emg_quality`.
    """

    values = _emg_array(samples)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("EMG samples must have shape (channels, samples)")
    if (
        isinstance(window_samples, bool)
        or not isinstance(window_samples, int)
        or window_samples < 1
    ):
        raise ValueError("window_samples must be a positive integer")
    hop = window_samples if hop_samples is None else hop_samples
    if isinstance(hop, bool) or not isinstance(hop, int) or hop < 1:
        raise ValueError("hop_samples must be a positive integer")
    if values.shape[1] < window_samples:
        return np.empty((0, values.shape[0], window_samples), dtype=float)
    starts = range(0, values.shape[1] - window_samples + 1, hop)
    return np.stack([values[:, start : start + window_samples] for start in starts])


# A descriptive alias for callers that prefer the longer name.
window_emg_signals = window_emg


@dataclass(frozen=True)
class EMGQuality:
    """Acquisition-quality result.  Any listed reason makes the window unusable."""

    valid: bool
    score: float
    reasons: tuple[str, ...] = ()
    channel_count: int = 0
    sample_count: int = 0
    sampling_rate_hz: float = 0.0
    saturation_fraction: float = 0.0
    contact_quality: float = 0.0
    rms: tuple[float, ...] = ()

    def metadata(self) -> dict[str, object]:
        return {
            "quality_reasons": list(self.reasons),
            "channel_count": self.channel_count,
            "sample_count": self.sample_count,
            "sampling_rate_hz": self.sampling_rate_hz,
            "saturation_fraction": self.saturation_fraction,
            "contact_quality": self.contact_quality,
            "channel_rms": list(self.rms),
        }


def assess_emg_quality(
    samples: object,
    *,
    sampling_rate_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    expected_channels: int = DEFAULT_CHANNELS,
    minimum_window_seconds: float = 0.1,
    saturation_full_scale: float = 1.0,
    saturation_threshold: float = 0.98,
    maximum_saturation_fraction: float = 0.01,
    contact_quality: float = 1.0,
    minimum_contact_quality: float = 0.6,
) -> EMGQuality:
    """Screen shape, rate, finite values, clipping/flatlines, and electrode contact.

    ``contact_quality`` must come from the acquisition system or an explicit external check;
    it is not inferred from a large EMG amplitude.  Saturation is measured against the known
    normalised/ADC full scale.  Invalid data produce diagnostics rather than decoder scores.
    """

    if (
        isinstance(expected_channels, bool)
        or not isinstance(expected_channels, int)
        or expected_channels < 1
    ):
        raise ValueError("expected_channels must be a positive integer")
    for name, value in (
        ("minimum_window_seconds", minimum_window_seconds),
        ("saturation_full_scale", saturation_full_scale),
        ("minimum_contact_quality", minimum_contact_quality),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{name} must be finite")
    if minimum_window_seconds <= 0 or saturation_full_scale <= 0:
        raise ValueError("window duration and saturation full scale must be positive")
    if not 0 < saturation_threshold <= 1:
        raise ValueError("saturation_threshold must be in (0, 1]")
    if not 0 <= maximum_saturation_fraction <= 1:
        raise ValueError("maximum_saturation_fraction must be in [0, 1]")
    if not 0 <= minimum_contact_quality <= 1:
        raise ValueError("minimum_contact_quality must be in [0, 1]")

    reasons: list[str] = []
    try:
        values = _emg_array(samples)
    except ValueError:
        return EMGQuality(False, 0.0, ("invalid_array",))
    channels = int(values.shape[0]) if values.ndim == 2 else 0
    count = int(values.shape[1]) if values.ndim == 2 else 0
    rate = float(sampling_rate_hz) if isinstance(sampling_rate_hz, (int, float)) else 0.0
    contact = float(contact_quality) if isinstance(contact_quality, (int, float)) else 0.0
    saturation_fraction = 0.0
    rms: tuple[float, ...] = ()

    if values.ndim != 2 or channels == 0 or count == 0:
        reasons.append("invalid_shape")
    if channels != expected_channels:
        reasons.append("channel_mismatch")
    if not isfinite(rate) or not MINIMUM_SAMPLING_RATE_HZ <= rate <= 100_000:
        reasons.append("invalid_sampling_rate")
    elif count < max(2, int(np.ceil(rate * minimum_window_seconds))):
        reasons.append("window_too_short")
    if not isfinite(contact) or not 0 <= contact <= 1:
        reasons.append("invalid_contact_quality")
        contact = 0.0
    elif contact < minimum_contact_quality:
        reasons.append("poor_contact")

    if values.ndim == 2 and values.size:
        finite = np.isfinite(values)
        if not finite.all():
            reasons.append("nonfinite_samples")
        # Clipping checks still run on the finite portion so diagnostics remain informative.
        finite_values = values[finite]
        if finite_values.size:
            saturation_fraction = float(
                np.mean(np.abs(finite_values) >= saturation_full_scale * saturation_threshold)
            )
            if saturation_fraction > maximum_saturation_fraction:
                reasons.append("saturation")
        if finite.all():
            rms = tuple(float(value) for value in np.sqrt(np.mean(values * values, axis=1)))
            if np.any(np.ptp(values, axis=1) <= 1e-12):
                reasons.append("flatline_channel")

    # Preserve order while avoiding duplicate flags when several checks reject the same array.
    reasons = list(dict.fromkeys(reasons))
    valid = not reasons
    score = contact if valid else 0.0
    if valid and maximum_saturation_fraction > 0:
        score *= max(0.0, 1.0 - saturation_fraction / maximum_saturation_fraction)
    return EMGQuality(
        valid=valid,
        score=float(np.clip(score, 0.0, 1.0)),
        reasons=tuple(reasons),
        channel_count=channels,
        sample_count=count,
        sampling_rate_hz=rate if isfinite(rate) else 0.0,
        saturation_fraction=saturation_fraction,
        contact_quality=contact,
        rms=rms,
    )


# A second readable name retained for acquisition adapters.
inspect_emg_window = assess_emg_quality


@dataclass(frozen=True)
class DecoderResult:
    probabilities: Mapping[Command | str, object]
    valid: bool = True
    metadata: Mapping[str, object] = field(default_factory=dict)


def invalid_silent_speech_reading(
    reason: str,
    *,
    created_at: float | None = None,
    sequence: int = 0,
    source_id: str = "unknown",
    calibration_id: str | None = None,
    metadata: Mapping[str, object] | None = None,
) -> ChannelReading:
    """Construct an explicit invalid STOP; consumers must never reuse an earlier motion cue."""

    details = dict(metadata or {})
    details["reason"] = str(reason)
    return ChannelReading(
        channel=SILENT_SPEECH_CHANNEL,
        probabilities={Command.STOP: 1.0},
        created_at=time() if created_at is None else created_at,
        sequence=sequence,
        quality=0.0,
        valid=False,
        source_id=source_id,
        calibration_id=calibration_id,
        metadata=details,
    )


class SilentSpeechDecoder(ABC):
    """Abstract template that applies acquisition checks before any command decoding."""

    default_source_id = "unknown"

    def __init__(
        self,
        *,
        sampling_rate_hz: float = DEFAULT_SAMPLING_RATE_HZ,
        expected_channels: int = DEFAULT_CHANNELS,
        minimum_window_seconds: float = 0.1,
        saturation_full_scale: float = 1.0,
        saturation_threshold: float = 0.98,
        maximum_saturation_fraction: float = 0.01,
        minimum_contact_quality: float = 0.6,
    ) -> None:
        # Validate configuration immediately, independently of any future input data.
        if (
            isinstance(sampling_rate_hz, bool)
            or not isinstance(sampling_rate_hz, (int, float))
            or not isfinite(sampling_rate_hz)
            or not MINIMUM_SAMPLING_RATE_HZ <= sampling_rate_hz <= 100_000
        ):
            raise ValueError("sampling_rate_hz must be finite and in [100, 100000]")
        assess_emg_quality(
            np.empty((expected_channels, 0)),
            sampling_rate_hz=sampling_rate_hz,
            expected_channels=expected_channels,
            minimum_window_seconds=minimum_window_seconds,
            saturation_full_scale=saturation_full_scale,
            saturation_threshold=saturation_threshold,
            maximum_saturation_fraction=maximum_saturation_fraction,
            minimum_contact_quality=minimum_contact_quality,
        )
        self.sampling_rate_hz = float(sampling_rate_hz)
        self.expected_channels = expected_channels
        self.minimum_window_seconds = float(minimum_window_seconds)
        self.saturation_full_scale = float(saturation_full_scale)
        self.saturation_threshold = float(saturation_threshold)
        self.maximum_saturation_fraction = float(maximum_saturation_fraction)
        self.minimum_contact_quality = float(minimum_contact_quality)

    @property
    def calibration_id(self) -> str | None:
        return None

    @abstractmethod
    def _decode_window(
        self, window: np.ndarray, *, sequence: int, cue: Command | str | None
    ) -> DecoderResult:
        """Decode a quality-approved window.  Implementations must not perform actuation."""

    def decode(
        self,
        samples: object,
        *,
        created_at: float | None = None,
        sequence: int = 0,
        contact_quality: float = 1.0,
        source_id: str | None = None,
        cue: Command | str | None = None,
    ) -> ChannelReading:
        timestamp = time() if created_at is None else created_at
        source = self.default_source_id if source_id is None else source_id
        quality = assess_emg_quality(
            samples,
            sampling_rate_hz=self.sampling_rate_hz,
            expected_channels=self.expected_channels,
            minimum_window_seconds=self.minimum_window_seconds,
            saturation_full_scale=self.saturation_full_scale,
            saturation_threshold=self.saturation_threshold,
            maximum_saturation_fraction=self.maximum_saturation_fraction,
            contact_quality=contact_quality,
            minimum_contact_quality=self.minimum_contact_quality,
        )
        metadata: dict[str, object] = {"decoder": type(self).__name__, **quality.metadata()}
        if not quality.valid:
            return invalid_silent_speech_reading(
                "signal_quality_rejected",
                created_at=timestamp,
                sequence=sequence,
                source_id=source,
                calibration_id=self.calibration_id,
                metadata=metadata,
            )
        try:
            result = self._decode_window(_emg_array(samples), sequence=sequence, cue=cue)
            result_metadata = {**metadata, **dict(result.metadata)}
            if not result.valid:
                return invalid_silent_speech_reading(
                    str(result.metadata.get("reason", "decoder_abstained")),
                    created_at=timestamp,
                    sequence=sequence,
                    source_id=source,
                    calibration_id=self.calibration_id,
                    metadata=result_metadata,
                )
            reading = ChannelReading(
                channel=SILENT_SPEECH_CHANNEL,
                probabilities=result.probabilities,
                created_at=timestamp,
                sequence=sequence,
                quality=quality.score,
                valid=True,
                source_id=source,
                calibration_id=self.calibration_id,
                metadata=result_metadata,
            )
        except Exception as exc:  # noqa: BLE001 - decoder plug-ins must fail closed at this boundary
            # Sensor/decoder failures are data failures, not permission to retain a motion intent.
            return invalid_silent_speech_reading(
                f"decoder_error:{type(exc).__name__}",
                created_at=timestamp,
                sequence=sequence,
                source_id=source,
                calibration_id=self.calibration_id,
                metadata=metadata,
            )
        return reading


class SimulatedSilentSpeechDecoder(SilentSpeechDecoder):
    """Deterministically turn an explicit simulation cue into a channel reading.

    This class deliberately performs no speech inference.  It is useful for integration tests and
    repeatable ROS demonstrations only.  ``confidence`` is a scripted output value, not measured
    recognition performance.
    """

    default_source_id = "simulation"

    def __init__(
        self,
        command: Command | str = Command.STOP,
        *,
        confidence: float = 0.9,
        seed: int = 0,
        **quality_options: object,
    ) -> None:
        super().__init__(**quality_options)
        self.command = _command(command)
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise TypeError("confidence must be a finite number in (0, 1]")
        if not isfinite(confidence) or not 0 < confidence <= 1:
            raise ValueError("confidence must be a finite number in (0, 1]")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.confidence = float(confidence)
        self.seed = seed

    @property
    def calibration_id(self) -> str | None:
        return f"simulation-seed-{self.seed}"

    def _decode_window(
        self, window: np.ndarray, *, sequence: int, cue: Command | str | None
    ) -> DecoderResult:
        del window  # The cue, not EMG morphology, drives this explicitly labelled simulation.
        selected = self.command if cue is None else _command(cue)
        commands = list(Command)
        probabilities = {command: 0.0 for command in commands}
        probabilities[selected] = self.confidence
        remainder = 1.0 - self.confidence
        if remainder:
            # Local seeded PRNG: no global random state and no cross-call hidden state.
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, sequence]))
            weights = rng.random(len(commands) - 1) + 1e-6
            weights /= weights.sum()
            for command, weight in zip(
                (command for command in commands if command != selected), weights, strict=True
            ):
                probabilities[command] = float(remainder * weight)
        return DecoderResult(
            probabilities,
            metadata={
                "simulated": True,
                "cue": selected.value,
                "probability_semantics": "scripted_simulation_not_recognition_accuracy",
            },
        )


def emg_features(samples: object) -> np.ndarray:
    """Extract simple per-channel RMS, mean-absolute-amplitude and zero-crossing features."""

    values = _emg_array(samples)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] < 2:
        raise ValueError("EMG features require shape (channels, samples), with at least 2 samples")
    if not np.isfinite(values).all():
        raise ValueError("EMG features require finite samples")
    centred = values - np.mean(values, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(values * values, axis=1))
    mean_absolute = np.mean(np.abs(values), axis=1)
    crossings = np.mean(centred[:, 1:] * centred[:, :-1] < 0, axis=1)
    # Log amplitude reduces the influence of gain; zero crossings remain in [0, 1].
    return np.concatenate((np.log1p(rms), np.log1p(mean_absolute), crossings))


class FeatureThresholdSilentSpeechDecoder(SilentSpeechDecoder):
    """Small nearest-centroid EMG baseline requiring an explicit personal calibration.

    Calibration requires labelled REST/STOP examples and at least one other command.  Distances
    are scaled by the person's robust feature dispersion.  A distant or ambiguous window always
    abstains to invalid STOP.  Output values are softmax heuristics, never claimed calibrated
    probabilities or evidence of silent-speech recognition accuracy.
    """

    default_source_id = "personal_emg"

    def __init__(
        self,
        *,
        maximum_distance: float = 2.0,
        minimum_margin: float = 0.05,
        temperature: float = 0.5,
        feature_scale_floor: float = 1e-3,
        **quality_options: object,
    ) -> None:
        super().__init__(**quality_options)
        for name, value in (
            ("maximum_distance", maximum_distance),
            ("temperature", temperature),
            ("feature_scale_floor", feature_scale_floor),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if (
            isinstance(minimum_margin, bool)
            or not isinstance(minimum_margin, (int, float))
            or not isfinite(minimum_margin)
            or minimum_margin < 0
        ):
            raise ValueError("minimum_margin must be finite and non-negative")
        self.maximum_distance = float(maximum_distance)
        self.minimum_margin = float(minimum_margin)
        self.temperature = float(temperature)
        self.feature_scale_floor = float(feature_scale_floor)
        self._calibration_id: str | None = None
        self._labels: tuple[Command, ...] = ()
        self._feature_center: np.ndarray | None = None
        self._feature_scale: np.ndarray | None = None
        self._centroids: np.ndarray | None = None

    @property
    def calibrated(self) -> bool:
        return self._centroids is not None

    @property
    def calibration_id(self) -> str | None:
        return self._calibration_id

    def _quality(self, window: object, contact_quality: float = 1.0) -> EMGQuality:
        return assess_emg_quality(
            window,
            sampling_rate_hz=self.sampling_rate_hz,
            expected_channels=self.expected_channels,
            minimum_window_seconds=self.minimum_window_seconds,
            saturation_full_scale=self.saturation_full_scale,
            saturation_threshold=self.saturation_threshold,
            maximum_saturation_fraction=self.maximum_saturation_fraction,
            contact_quality=contact_quality,
            minimum_contact_quality=self.minimum_contact_quality,
        )

    def calibrate(
        self,
        windows: Sequence[object],
        labels: Sequence[Command | str],
        *,
        person_id: str = "personal",
        contact_quality: float | Sequence[float] = 1.0,
    ) -> FeatureThresholdSilentSpeechDecoder:
        """Fit only explicitly labelled, quality-approved windows for one person."""

        if len(windows) != len(labels) or len(windows) < 2:
            raise ValueError("calibration needs equally sized window/label sequences (at least 2)")
        commands = tuple(_command(label) for label in labels)
        if Command.STOP not in commands or len(set(commands)) < 2:
            raise ValueError("calibration requires STOP and at least one other command")
        if not isinstance(person_id, str) or not person_id.strip():
            raise ValueError("person_id must be a non-empty string")
        if isinstance(contact_quality, (int, float)):
            contacts = [float(contact_quality)] * len(windows)
        else:
            contacts = list(contact_quality)
            if len(contacts) != len(windows):
                raise ValueError("contact_quality sequence must align with calibration windows")
        feature_rows: list[np.ndarray] = []
        for index, (window, contact) in enumerate(zip(windows, contacts, strict=True)):
            quality = self._quality(window, contact)
            if not quality.valid:
                raise ValueError(
                    f"calibration window {index} rejected: {', '.join(quality.reasons)}"
                )
            feature_rows.append(emg_features(window))
        matrix = np.stack(feature_rows)
        center = np.median(matrix, axis=0)
        scale = np.maximum(
            1.4826 * np.median(np.abs(matrix - center), axis=0), self.feature_scale_floor
        )
        scaled = (matrix - center) / scale
        ordered_labels = tuple(command for command in Command if command in commands)
        centroids = np.stack(
            [
                np.median(
                    scaled[np.fromiter((item == command for item in commands), dtype=bool)],
                    axis=0,
                )
                for command in ordered_labels
            ]
        )
        digest_payload = {
            "schema": CALIBRATION_SCHEMA,
            "version": CALIBRATION_VERSION,
            "person_id": person_id,
            "sampling_rate_hz": self.sampling_rate_hz,
            "channels": self.expected_channels,
            "labels": [command.value for command in ordered_labels],
            "feature_center": center.tolist(),
            "feature_scale": scale.tolist(),
            "centroids": centroids.tolist(),
        }
        digest = hashlib.sha256(
            json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
        self._feature_center = center
        self._feature_scale = scale
        self._centroids = centroids
        self._labels = ordered_labels
        self._calibration_id = f"emg-{digest}"
        return self

    # Familiar estimator spelling without introducing an estimator/dependency stack.
    fit = calibrate

    def _decode_window(
        self, window: np.ndarray, *, sequence: int, cue: Command | str | None
    ) -> DecoderResult:
        del sequence
        if cue is not None:
            raise ValueError("personal EMG decoding does not accept simulation cues")
        if not self.calibrated:
            return DecoderResult(
                {Command.STOP: 1.0},
                valid=False,
                metadata={"reason": "personal_calibration_required"},
            )
        assert self._feature_center is not None
        assert self._feature_scale is not None
        assert self._centroids is not None
        feature = emg_features(window)
        if feature.shape != self._feature_center.shape:
            raise ValueError("EMG feature dimension differs from personal calibration")
        scaled = (feature - self._feature_center) / self._feature_scale
        distances = np.sqrt(np.mean((self._centroids - scaled) ** 2, axis=1))
        order = np.argsort(distances)
        nearest_index = int(order[0])
        nearest = self._labels[nearest_index]
        distance = float(distances[nearest_index])
        margin = float(distances[int(order[1])] - distance) if len(order) > 1 else float("inf")
        if distance > self.maximum_distance or margin < self.minimum_margin:
            return DecoderResult(
                {Command.STOP: 1.0},
                valid=False,
                metadata={
                    "reason": "ambiguous_or_out_of_calibration_range",
                    "nearest_command": nearest.value,
                    "distance": distance,
                    "margin": margin if isfinite(margin) else None,
                    "probability_semantics": "abstained",
                },
            )
        logits = -(distances - distances[nearest_index]) / self.temperature
        weights = np.exp(logits)
        weights /= weights.sum()
        probabilities = {command: 0.0 for command in Command}
        for command, weight in zip(self._labels, weights, strict=True):
            probabilities[command] = float(weight)
        return DecoderResult(
            probabilities,
            metadata={
                "nearest_command": nearest.value,
                "distance": distance,
                "margin": margin if isfinite(margin) else None,
                "features": feature.tolist(),
                "probability_semantics": "heuristic_decision_weights_not_calibrated_accuracy",
            },
        )

    def calibration_payload(self) -> dict[str, object]:
        """Return JSON-safe personal parameters; no raw recordings are included."""

        if not self.calibrated:
            raise RuntimeError("personal calibration has not been fitted")
        assert self._feature_center is not None
        assert self._feature_scale is not None
        assert self._centroids is not None
        return {
            "schema": CALIBRATION_SCHEMA,
            "version": CALIBRATION_VERSION,
            "calibration_id": self._calibration_id,
            "sampling_rate_hz": self.sampling_rate_hz,
            "channels": self.expected_channels,
            "labels": [command.value for command in self._labels],
            "feature_center": self._feature_center.tolist(),
            "feature_scale": self._feature_scale.tolist(),
            "centroids": self._centroids.tolist(),
            "probability_semantics": "heuristic_decision_weights_not_calibrated_accuracy",
        }

    def save_calibration(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(self.calibration_payload(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def load_calibration(
        self, source: str | Path | Mapping[str, object]
    ) -> FeatureThresholdSilentSpeechDecoder:
        """Load validated JSON parameters, refusing a different rate/channel configuration."""

        if isinstance(source, Mapping):
            payload = dict(source)
        else:
            try:
                payload = json.loads(Path(source).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError("could not load personal EMG calibration JSON") from exc
        if not isinstance(payload, dict):
            raise TypeError("personal EMG calibration must be a JSON object")
        if (
            payload.get("schema") != CALIBRATION_SCHEMA
            or payload.get("version") != CALIBRATION_VERSION
        ):
            raise ValueError("unsupported personal EMG calibration schema or version")
        try:
            labels = tuple(_command(label) for label in payload["labels"])
            center = np.asarray(payload["feature_center"], dtype=float)
            scale = np.asarray(payload["feature_scale"], dtype=float)
            centroids = np.asarray(payload["centroids"], dtype=float)
            calibration_id = payload["calibration_id"]
            rate = float(payload["sampling_rate_hz"])
            channels = int(payload["channels"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("malformed personal EMG calibration") from exc
        if Command.STOP not in labels or len(set(labels)) < 2 or len(labels) != len(set(labels)):
            raise ValueError("calibration labels must uniquely include STOP and another command")
        if (
            rate != self.sampling_rate_hz
            or channels != self.expected_channels
            or center.ndim != 1
            or center.size == 0
            or scale.shape != center.shape
            or centroids.shape != (len(labels), len(center))
            or not np.isfinite(center).all()
            or not np.isfinite(scale).all()
            or not np.isfinite(centroids).all()
            or np.any(scale <= 0)
            or not isinstance(calibration_id, str)
            or not calibration_id.strip()
        ):
            raise ValueError("personal EMG calibration dimensions or acquisition settings mismatch")
        self._labels = labels
        self._feature_center = center
        self._feature_scale = scale
        self._centroids = centroids
        self._calibration_id = calibration_id
        return self

    @classmethod
    def from_calibration(
        cls, source: str | Path | Mapping[str, object], **options: object
    ) -> FeatureThresholdSilentSpeechDecoder:
        """Construct from JSON, defaulting rate/channels to those stored in the calibration."""

        if "sampling_rate_hz" not in options or "expected_channels" not in options:
            if isinstance(source, Mapping):
                payload = source
            else:
                payload = json.loads(Path(source).read_text(encoding="utf-8"))
            options.setdefault("sampling_rate_hz", float(payload["sampling_rate_hz"]))
            options.setdefault("expected_channels", int(payload["channels"]))
        return cls(**options).load_calibration(source)


@dataclass(frozen=True)
class EMGFrame:
    """One source window plus measured contact state; ``cue`` is simulation-only metadata."""

    samples: np.ndarray
    contact_quality: float = 1.0
    cue: Command | None = None


@runtime_checkable
class EMGSource(Protocol):
    """Minimal interface for simulated, replayed, or explicitly enabled hardware sources."""

    def read_window(self) -> np.ndarray | EMGFrame: ...

    def close(self) -> None: ...


def simulate_emg_window(
    command: Command | str = Command.STOP,
    *,
    sampling_rate_hz: float = DEFAULT_SAMPLING_RATE_HZ,
    window_samples: int = DEFAULT_WINDOW_SAMPLES,
    channels: int = DEFAULT_CHANNELS,
    seed: int = 0,
    noise_std: float = 0.008,
) -> np.ndarray:
    """Generate repeatable, non-clipped two-muscle-like signals for integration simulation.

    These waveforms are synthetic fixtures, not physiological recordings and not a validation of
    electrode placement, recognition performance, or hardware.
    """

    selected = _command(command)
    if not isfinite(sampling_rate_hz) or sampling_rate_hz < MINIMUM_SAMPLING_RATE_HZ:
        raise ValueError("sampling_rate_hz is too low or non-finite")
    if (
        isinstance(window_samples, bool)
        or not isinstance(window_samples, int)
        or window_samples < 2
    ):
        raise ValueError("window_samples must be an integer of at least 2")
    if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
        raise ValueError("channels must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isfinite(noise_std) or not 0 <= noise_std < 0.1:
        raise ValueError("noise_std must be in [0, 0.1)")

    # Explicitly arbitrary fixture patterns. STOP retains low noise so flatline/contact checks
    # remain meaningful even during simulated rest.
    frequency = {
        Command.STOP: 12.0,
        Command.LEFT: 35.0,
        Command.RIGHT: 35.0,
        Command.FORWARD: 55.0,
        Command.BACK: 25.0,
    }[selected]
    amplitude = 0.015 if selected == Command.STOP else 0.20
    ratios = {
        Command.LEFT: (1.0, 0.35),
        Command.RIGHT: (0.35, 1.0),
        Command.FORWARD: (0.8, 0.8),
        Command.BACK: (0.7, -0.7),
    }.get(selected, (0.4, 0.4))
    t = np.arange(window_samples, dtype=float) / sampling_rate_hz
    rng = np.random.default_rng(
        np.random.SeedSequence([seed, int(sampling_rate_hz), window_samples])
    )
    result = np.empty((channels, window_samples), dtype=float)
    for channel in range(channels):
        ratio = ratios[channel % 2]
        phase = channel * np.pi / 3
        result[channel] = (
            amplitude
            * ratio
            * (
                np.sin(2 * np.pi * frequency * t + phase)
                + 0.3 * np.sin(2 * np.pi * (frequency * 1.7) * t - phase)
            )
        )
    result += rng.normal(0.0, noise_std, result.shape)
    return result


class SimulatedEMGSource:
    """Repeatable source cycling through explicitly scripted cues (STOP by default)."""

    def __init__(
        self,
        commands: Sequence[Command | str] = (Command.STOP,),
        *,
        sampling_rate_hz: float = DEFAULT_SAMPLING_RATE_HZ,
        window_samples: int = DEFAULT_WINDOW_SAMPLES,
        channels: int = DEFAULT_CHANNELS,
        seed: int = 0,
    ) -> None:
        self.commands = tuple(_command(command) for command in commands)
        if not self.commands:
            raise ValueError("at least one simulated command is required")
        self.sampling_rate_hz = float(sampling_rate_hz)
        self.window_samples = window_samples
        self.channels = channels
        self.seed = seed
        self.sequence = 0

    def read_window(self) -> EMGFrame:
        cue = self.commands[self.sequence % len(self.commands)]
        samples = simulate_emg_window(
            cue,
            sampling_rate_hz=self.sampling_rate_hz,
            window_samples=self.window_samples,
            channels=self.channels,
            seed=self.seed + self.sequence,
        )
        self.sequence += 1
        return EMGFrame(samples=samples, contact_quality=1.0, cue=cue)

    def close(self) -> None:
        return None


class SerialEMGSource:
    """Opt-in CSV-over-serial source; pyserial is imported only after explicit enablement.

    Each non-empty line must contain exactly ``channels`` finite numeric values.  ``read_window``
    collects ``window_samples`` rows and returns ``(channels, samples)``.  Contact quality is not
    invented by this adapter and must be supplied independently to the decoder.
    """

    def __init__(
        self,
        port: str,
        *,
        baudrate: int = 115200,
        timeout_seconds: float = 0.2,
        channels: int = DEFAULT_CHANNELS,
        window_samples: int = DEFAULT_WINDOW_SAMPLES,
        enabled: bool = False,
    ) -> None:
        if enabled is not True:
            raise RuntimeError("real serial EMG hardware requires explicit enabled=True")
        if not isinstance(port, str) or not port.strip():
            raise ValueError("a non-empty serial port is required")
        if isinstance(baudrate, bool) or not isinstance(baudrate, int) or baudrate <= 0:
            raise ValueError("baudrate must be a positive integer")
        if not isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be a positive integer")
        if (
            isinstance(window_samples, bool)
            or not isinstance(window_samples, int)
            or window_samples < 2
        ):
            raise ValueError("window_samples must be an integer of at least 2")
        try:
            serial = importlib.import_module("serial")
        except ImportError as exc:
            raise RuntimeError("real serial EMG requires the optional 'pyserial' package") from exc
        self.channels = channels
        self.window_samples = window_samples
        try:
            self._serial = serial.Serial(port=port, baudrate=baudrate, timeout=timeout_seconds)
        except Exception as exc:
            raise RuntimeError(f"could not open real EMG serial source: {exc}") from exc

    def read_window(self) -> np.ndarray:
        rows: list[list[float]] = []
        while len(rows) < self.window_samples:
            raw = self._serial.readline()
            if not raw:
                raise TimeoutError("timed out waiting for a complete EMG window")
            try:
                line = raw.decode("ascii").strip()
            except (UnicodeDecodeError, AttributeError) as exc:
                raise ValueError("serial EMG rows must be ASCII CSV") from exc
            if not line:
                continue
            try:
                row = [float(item.strip()) for item in line.split(",")]
            except ValueError as exc:
                raise ValueError("serial EMG row contains a non-numeric value") from exc
            if len(row) != self.channels or not np.isfinite(row).all():
                raise ValueError("serial EMG row has wrong channels or non-finite values")
            rows.append(row)
        return np.asarray(rows, dtype=float).T

    def close(self) -> None:
        serial = getattr(self, "_serial", None)
        if serial is not None:
            serial.close()


__all__ = [
    "CALIBRATION_SCHEMA",
    "CALIBRATION_VERSION",
    "CHANNEL_NAMES",
    "SILENT_SPEECH_CHANNEL",
    "DecoderResult",
    "EMGFrame",
    "EMGQuality",
    "EMGSource",
    "FeatureThresholdSilentSpeechDecoder",
    "SerialEMGSource",
    "SilentSpeechDecoder",
    "SimulatedEMGSource",
    "SimulatedSilentSpeechDecoder",
    "assess_emg_quality",
    "emg_features",
    "inspect_emg_window",
    "invalid_silent_speech_reading",
    "simulate_emg_window",
    "window_emg",
    "window_emg_signals",
]
