"""Run-time health monitor for the EEG prediction stream.

The SafetyGate judges one prediction at a time. This monitor watches the stream: a decoder that
froze, a clock that jumped, a link that dropped for seconds, a command that flips every window,
or probabilities that became suspiciously sure (or lost all structure) are all reasons to stop
that no single prediction shows. Any fault latches: the chair stays stopped until a run of clean
predictions has been seen.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite

from .models import Command, Prediction
from .safety_gate import normalized_entropy

FAULT_BACKWARDS = "time_went_backwards"
FAULT_FUTURE = "timestamp_in_future"
FAULT_LATENCY = "latency_over_budget"
FAULT_GAP = "prediction_gap"
FAULT_FLAPPING = "command_flapping"
FAULT_FROZEN = "frozen_decoder"
FAULT_DRIFT = "decoder_drift"
LATCHED = "health_latched"


@dataclass(frozen=True)
class HealthConfig:
    max_latency_s: float = 0.40
    future_tolerance_s: float = 0.05
    max_gap_s: float = 3.0
    flip_window_s: float = 4.0
    max_flips_in_window: int = 4
    frozen_repeats: int = 6
    drift_window: int = 20
    min_mean_entropy: float = 0.02
    max_mean_entropy: float = 0.97
    clean_windows_to_recover: int = 5

    def __post_init__(self) -> None:
        positives = (self.max_latency_s, self.max_gap_s, self.flip_window_s)
        if any(not (isfinite(value) and value > 0) for value in positives):
            raise ValueError("latency, gap and flip window must be positive and finite")
        if not (isfinite(self.future_tolerance_s) and self.future_tolerance_s >= 0):
            raise ValueError("future_tolerance_s must be non-negative and finite")
        counts = (self.max_flips_in_window, self.frozen_repeats, self.drift_window,
                  self.clean_windows_to_recover)
        if any(not isinstance(value, int) or value < 1 for value in counts):
            raise ValueError("counts must be positive integers")
        if not 0 <= self.min_mean_entropy < self.max_mean_entropy <= 1:
            raise ValueError("entropy band must satisfy 0 <= min < max <= 1")


class HealthMonitor:
    def __init__(self, config: HealthConfig | None = None) -> None:
        self.config = config or HealthConfig()
        self.reset()

    def reset(self) -> None:
        self._last_created: float | None = None
        self._last_command: Command | None = None
        self._flips: deque[float] = deque()
        self._last_vector: tuple[float, ...] | None = None
        self._repeats = 0
        self._entropies: deque[float] = deque(maxlen=self.config.drift_window)
        self._clean_streak = 0
        self.latched = False
        self.fault_count = 0

    def observe(self, prediction: Prediction, now: float) -> tuple[str, ...]:
        """Faults for this prediction, plus ``health_latched`` while recovering; () if healthy."""

        config = self.config
        faults: list[str] = []
        created = prediction.created_at
        if not (isfinite(created) and isfinite(now)):
            return self._record([FAULT_BACKWARDS])
        if self._last_created is not None:
            if created < self._last_created - 1e-9:
                faults.append(FAULT_BACKWARDS)
            elif created - self._last_created > config.max_gap_s:
                faults.append(FAULT_GAP)
        if created > now + config.future_tolerance_s:
            faults.append(FAULT_FUTURE)
        if now - created > config.max_latency_s:
            faults.append(FAULT_LATENCY)
        if FAULT_BACKWARDS not in faults:  # one bad timestamp must not poison the next check
            self._last_created = created

        if prediction.valid:
            vector = tuple(round(value, 9) for value in prediction.probabilities.values())
            self._repeats = self._repeats + 1 if vector == self._last_vector else 1
            self._last_vector = vector
            if self._repeats >= config.frozen_repeats:
                faults.append(FAULT_FROZEN)
            self._entropies.append(normalized_entropy(prediction.probabilities))
            if len(self._entropies) == config.drift_window:
                mean_entropy = sum(self._entropies) / len(self._entropies)
                if not config.min_mean_entropy <= mean_entropy <= config.max_mean_entropy:
                    faults.append(FAULT_DRIFT)

        if prediction.command != self._last_command:
            if self._last_command is not None:
                self._flips.append(created)
            self._last_command = prediction.command
        while self._flips and created - self._flips[0] > config.flip_window_s:
            self._flips.popleft()
        if len(self._flips) > config.max_flips_in_window:
            faults.append(FAULT_FLAPPING)
        return self._record(faults)

    def _record(self, faults: list[str]) -> tuple[str, ...]:
        if faults:
            self.fault_count += 1
            self.latched = True
            self._clean_streak = 0
            return tuple(dict.fromkeys(faults))
        if self.latched:
            self._clean_streak += 1
            if self._clean_streak >= self.config.clean_windows_to_recover:
                self.latched = False
                self._clean_streak = 0
                return ()
            return (LATCHED,)
        return ()
