"""Confidence calibration for the EEG decoder (pure Python, no extra dependencies).

A decoder's "0.80" is only a safety signal if about 80% of such windows really are right. A
temperature fitted on held-out people turns the raw probabilities into numbers the SafetyGate
thresholds can be reasoned about. Temperature scaling never changes which class has the highest
probability, so it cannot turn one command into another; it only changes how sure the gate is.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import exp, isfinite, log

from .models import Command

MIN_TEMPERATURE = 0.25
MAX_TEMPERATURE = 5.0
_FLOOR = 1e-12


def _scaled(row: Sequence[float], temperature: float) -> list[float]:
    logits = [log(max(value, _FLOOR)) / temperature for value in row]
    peak = max(logits)
    weights = [exp(value - peak) for value in logits]
    total = sum(weights)
    return [value / total for value in weights]


def _check_rows(rows: Sequence[Sequence[float]], labels: Sequence[int]) -> None:
    if not rows or len(rows) != len(labels):
        raise ValueError("rows and labels must be non-empty and the same length")
    width = len(rows[0])
    for row, label in zip(rows, labels, strict=True):
        if len(row) != width or not 0 <= int(label) < width:
            raise ValueError("every row needs the same width and a label inside it")
        if any(not isfinite(value) or value < 0 for value in row):
            raise ValueError("probabilities must be finite and non-negative")


def negative_log_likelihood(
    rows: Sequence[Sequence[float]], labels: Sequence[int], temperature: float = 1.0
) -> float:
    _check_rows(rows, labels)
    return -sum(
        log(max(_scaled(row, temperature)[int(label)], _FLOOR))
        for row, label in zip(rows, labels, strict=True)
    ) / len(rows)


def expected_calibration_error(
    rows: Sequence[Sequence[float]],
    labels: Sequence[int],
    temperature: float = 1.0,
    bins: int = 10,
) -> float:
    """Average gap between stated confidence and actual accuracy, weighted by bin size."""

    _check_rows(rows, labels)
    if bins < 1:
        raise ValueError("bins must be positive")
    totals = [[0, 0.0, 0.0] for _ in range(bins)]  # count, confidence sum, hits
    for row, label in zip(rows, labels, strict=True):
        probabilities = _scaled(row, temperature)
        top = max(range(len(probabilities)), key=probabilities.__getitem__)
        slot = min(bins - 1, int(probabilities[top] * bins))
        totals[slot][0] += 1
        totals[slot][1] += probabilities[top]
        totals[slot][2] += top == int(label)
    return sum(
        abs(confidence - hits) for count, confidence, hits in totals if count
    ) / len(rows)


def fit_temperature(rows: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """Temperature that minimises the held-out log loss (grid, then three refinements)."""

    _check_rows(rows, labels)
    low, high = MIN_TEMPERATURE, MAX_TEMPERATURE
    best = 1.0
    for _ in range(4):
        grid = [low + (high - low) * step / 20 for step in range(21)]
        best = min(grid, key=lambda value: negative_log_likelihood(rows, labels, value))
        width = (high - low) / 20
        low, high = max(MIN_TEMPERATURE, best - width), min(MAX_TEMPERATURE, best + width)
    return float(best)


@dataclass(frozen=True)
class TemperatureCalibrator:
    temperature: float = 1.0

    def __post_init__(self) -> None:
        if not (isfinite(self.temperature) and MIN_TEMPERATURE <= self.temperature <= MAX_TEMPERATURE):
            raise ValueError(
                f"temperature must be in [{MIN_TEMPERATURE}, {MAX_TEMPERATURE}]"
            )

    @classmethod
    def fit(cls, rows: Sequence[Sequence[float]], labels: Sequence[int]) -> TemperatureCalibrator:
        return cls(fit_temperature(rows, labels))

    def apply(self, probabilities: dict[Command, float]) -> dict[Command, float]:
        """Calibrated copy of ``probabilities``; an invalid vector is returned unchanged so the
        gate still rejects it."""

        values = list(probabilities.values())
        if not values or any(not isfinite(value) or value < 0 for value in values):
            return dict(probabilities)
        if abs(sum(values) - 1.0) > 1e-6:
            return dict(probabilities)
        scaled = _scaled(values, self.temperature)
        return dict(zip(probabilities, scaled, strict=True))
