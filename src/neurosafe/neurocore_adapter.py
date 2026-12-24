"""Adaptive shared-runtime EEG shadow decoder; SafetyGate remains authoritative."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from neurocore.learning import SpikingPatternAssociator


@dataclass(frozen=True)
class AdaptiveEEGResult:
    entity_id: str
    context_id: str
    label: str | None
    probabilities: dict[str, float]
    spikes: dict[str, int]


class NeuroCoreEEGAdapter:
    """Learn cue-aligned class evidence without replacing CSP/LDA or SafetyGate."""

    def __init__(
        self, labels: Sequence[str] = ("REST", "LEFT", "RIGHT"), *, seed: int = 0,
        architecture: str = "p2",
    ) -> None:
        self.labels = tuple(labels)
        if architecture not in {"p2", "p3"}:
            raise ValueError("architecture must be 'p2' or 'p3'")
        self.architecture = architecture
        if architecture == "p3":
            from neurocore.learning import TemporalPatternAssociator
            self.associator = TemporalPatternAssociator(self.labels, seed=seed)
        else:
            self.associator = SpikingPatternAssociator(self.labels, seed=seed)

    @staticmethod
    def _probabilities(values: Sequence[float] | Sequence[Sequence[float]]) -> np.ndarray:
        probabilities = np.asarray(values, dtype=float)
        if probabilities.ndim not in {1, 2} or not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
            raise ValueError("EEG probabilities must be finite and non-negative")
        total = probabilities.sum(axis=-1, keepdims=True)
        if np.any(total <= 0):
            raise ValueError("EEG probabilities must have positive mass")
        return probabilities / total

    def _temporal(self, values):
        probabilities = self._probabilities(values)
        if self.architecture == "p3" and probabilities.ndim == 1:
            return probabilities.reshape(1, -1)
        if self.architecture == "p2" and probabilities.ndim != 1:
            raise ValueError("P2 accepts one averaged probability vector")
        return probabilities

    def infer(self, values: Sequence[float], *, entity_id: str = "cohort", context_id: str = "default") -> AdaptiveEEGResult:
        result = self.associator.observe(entity_id, self._temporal(values), context_id=context_id)
        return AdaptiveEEGResult(entity_id, context_id, result.label, result.probabilities, result.spikes)

    def learn(
        self,
        values: Sequence[float],
        label: str,
        *,
        entity_id: str = "cohort",
        context_id: str = "default",
        verified: bool = False,
    ) -> AdaptiveEEGResult:
        if label not in self.labels:
            raise ValueError("unknown EEG teacher label")
        result = self.associator.observe(
            entity_id, self._temporal(values), context_id=context_id,
            label=label, learn=True, trusted=verified,
        )
        return AdaptiveEEGResult(entity_id, context_id, result.label, result.probabilities, result.spikes)
