"""Python decoder and replay adapter for the Limb Lab v4 PhysioNet artifact."""

from __future__ import annotations

import base64
import gzip
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .signals import SignalEvent, SignalSequence

INTENTS = {
    "REST": "HOLD",
    "LEFT_FIST": "CLOSE_LEFT_HAND",
    "RIGHT_FIST": "CLOSE_RIGHT_HAND",
    "BOTH_FISTS": "CLOSE_BOTH_HANDS",
    "BOTH_FEET": "HOLD",
}


@dataclass(frozen=True)
class EEGWindow:
    run: int
    sample: int
    cue: str
    scores: tuple[float, ...]
    traces_uv: tuple[tuple[float, ...], ...]
    raw_uv_i16le: str | None


@dataclass(frozen=True)
class EEGReplay:
    subject: int
    rest_threshold: float
    margin: float
    classes: tuple[str, ...]
    channels: tuple[str, ...]
    trace_channels: tuple[str, ...]
    windows: tuple[EEGWindow, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    filters: tuple[np.ndarray, ...]
    raw_step_v: float


@dataclass(frozen=True)
class EEGDecision:
    prediction: str
    output: str
    confidence: float
    separation: float
    reason: str


def load_limb_lab_eeg(path: str | Path) -> EEGReplay:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    return EEGReplay(
        subject=data["subject"],
        rest_threshold=data["threshold"],
        margin=data["margin"],
        classes=tuple(data["classes"]),
        channels=tuple(data["channels"]),
        trace_channels=tuple(data["trace_channels"]),
        windows=tuple(
            EEGWindow(
                row["run"],
                row["sample"],
                row["cue"],
                tuple(row["p"]),
                tuple(tuple(trace) for trace in row["traces"]),
                row.get("raw_uv_i16le"),
            )
            for row in data["cases"]
        ),
        mean=np.asarray(data["mean"]),
        scale=np.asarray(data["scale"]),
        weights=np.asarray(data["weights"]),
        bias=np.asarray(data["bias"]),
        filters=tuple(np.asarray(item["sos"]) for item in data["filters"]),
        raw_step_v=data["raw_step_v"],
    )


def decode_window(model: EEGReplay, samples: np.ndarray) -> tuple[float, ...]:
    """Score one volts window in the fixed 64-channel montage at 160 Hz."""
    from scipy.signal import sosfiltfilt

    data = np.asarray(samples, dtype=float)
    if (
        data.shape != (len(model.channels), 400)
        or not np.isfinite(data).all()
        or np.max(np.abs(data)) > 0.01
        or (np.ptp(data, axis=1) < 1e-12).any()
    ):
        raise ValueError("Expected 64 valid non-flat channels of 400 samples in volts")
    features = np.concatenate(
        [np.log(sosfiltfilt(sos, data).var(axis=1) + 1e-20) for sos in model.filters]
    )
    scores = model.weights @ ((features - model.mean) / model.scale) + model.bias
    scaled = np.exp(scores - scores.max())
    return tuple((scaled / scaled.sum()).tolist())


def recompute_recorded_window(model: EEGReplay, window: EEGWindow) -> tuple[float, ...]:
    if window.raw_uv_i16le is None:
        raise ValueError("This window contains saved scores and traces only")
    raw = base64.b64decode(window.raw_uv_i16le, validate=True)
    raw_values = np.frombuffer(raw, dtype="<i2").reshape(len(model.channels), -1)
    return decode_window(model, raw_values * model.raw_step_v)


def decide(
    model: EEGReplay, scores: tuple[float, ...], threshold: float, margin: float
) -> EEGDecision:
    values = np.asarray(scores, dtype=float)
    if (
        values.shape != (len(model.classes),)
        or not np.isfinite(values).all()
        or np.any((values < 0) | (values > 1))
        or not np.isclose(values.sum(), 1, atol=1e-6)
        or not 0 <= threshold <= 1
        or not 0 <= margin <= 1
    ):
        raise ValueError("Expected normalized class scores and thresholds in [0, 1]")
    order = np.argsort(-values, kind="stable")
    prediction = model.classes[order[0]]
    confidence = float(values[order[0]])
    separation = confidence - float(values[order[1]])
    if prediction == "REST":
        output, reason = "REST", "rest"
    elif confidence < threshold:
        output, reason = "REST", "below_score_threshold"
    elif separation < margin:
        output, reason = "REST", "below_score_margin"
    else:
        output, reason = prediction, "accepted"
    return EEGDecision(prediction, output, confidence, separation, reason)


def summarize(model: EEGReplay, threshold: float, margin: float) -> dict[str, int]:
    counts = Counter(
        {
            "windows": len(model.windows),
            "rest_windows": 0,
            "movement_windows": 0,
            "top_class_correct": 0,
            "movement_correct": 0,
            "wrong_movement": 0,
            "rest_false_motion": 0,
        }
    )
    for window in model.windows:
        decision = decide(model, window.scores, threshold, margin)
        counts["top_class_correct"] += decision.prediction == window.cue
        counts["rest_windows" if window.cue == "REST" else "movement_windows"] += 1
        if decision.output != "REST":
            if window.cue == "REST":
                counts["rest_false_motion"] += 1
            elif decision.output == window.cue:
                counts["movement_correct"] += 1
            else:
                counts["wrong_movement"] += 1
    return dict(counts)


def make_eeg_sequence(model: EEGReplay, window: EEGWindow, decision: EEGDecision) -> SignalSequence:
    intent = INTENTS[decision.output]
    note = (
        "Foot imagery has no motion mapping in the upper-limb rig."
        if decision.output == "BOTH_FEET"
        else decision.reason
    )
    return SignalSequence(
        signal_id=f"s{model.subject:03d}-r{window.run:02d}-{window.sample}",
        name="Limb Lab v4 offline EEG",
        description="Five-class imagery prediction checked before virtual hand motion.",
        source_type="limb_lab_v4_eeg",
        events=(SignalEvent(0, intent, decision.confidence, true_label=window.cue, note=note),),
    )
