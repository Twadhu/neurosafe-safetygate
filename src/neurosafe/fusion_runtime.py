"""Simulation-first runtime for timestamped, multi-channel intent fusion.

The runtime owns transport-independent stream validation and hands only fresh, accepted
readings to :class:`StreamingBrain`.  Wall-clock timestamps describe when evidence was
created; monotonic receive times bound how long a cached reading may be reused.  Neither
this module nor ``StreamingBrain`` authorises motion: the resulting prediction must still
pass through a safety gate.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite

from .intent_channels import CHANNEL_NAMES, ChannelReading
from .models import Prediction
from .spiking_brain import StreamingBrain


@dataclass(frozen=True)
class FusionConfig:
    """Admission and cache limits for intent evidence."""

    min_quality: float = 0.5
    max_age_s: float = 0.75
    future_tolerance_s: float = 0.05

    def __post_init__(self) -> None:
        if not isfinite(self.min_quality) or not 0.0 <= self.min_quality <= 1.0:
            raise ValueError("min_quality must be finite and in [0, 1]")
        if not isfinite(self.max_age_s) or self.max_age_s <= 0.0:
            raise ValueError("max_age_s must be finite and positive")
        if not isfinite(self.future_tolerance_s) or self.future_tolerance_s < 0.0:
            raise ValueError("future_tolerance_s must be finite and non-negative")


@dataclass(frozen=True)
class FusionResult:
    """One ingest outcome; ``prediction`` is absent while evidence is pending or rejected."""

    prediction: Prediction | None
    sources: tuple[str, ...]
    channel_quality: Mapping[str, float]
    diagnostics: Mapping[str, object]

    @property
    def status(self) -> str:
        return str(self.diagnostics["status"])

    @property
    def accepted(self) -> bool:
        return bool(self.diagnostics["accepted"])


@dataclass(frozen=True)
class _ReceivedReading:
    reading: ChannelReading
    received_monotonic: float


class FusionRuntime:
    """Validate intent streams and advance one ``StreamingBrain`` decision at a time.

    ``now`` is the same wall-clock epoch as ``ChannelReading.created_at`` and
    ``received_monotonic`` comes from ``time.monotonic()``.  Supplying both clocks makes
    deterministic simulation possible without ROS or sleeps.  Sequences are tracked per
    channel for the lifetime of the runtime, including after a cached reading expires.
    """

    def __init__(
        self,
        brain: StreamingBrain | None = None,
        config: FusionConfig | None = None,
        *,
        seed: int = 0,
    ) -> None:
        self.config = config or FusionConfig()
        self.brain = brain or StreamingBrain(CHANNEL_NAMES, seed=seed)
        if tuple(self.brain.channels) != CHANNEL_NAMES:
            raise ValueError(f"brain channels must be exactly {CHANNEL_NAMES}")
        self._latest: dict[str, _ReceivedReading] = {}
        self._sequences = {channel: -1 for channel in CHANNEL_NAMES}
        self._decision_sequence = 0
        self._last_decision: FusionResult | None = None
        self._last_feedback_decision: int | None = None

    def _fresh(self, now: float, received_monotonic: float) -> dict[str, _ReceivedReading]:
        fresh: dict[str, _ReceivedReading] = {}
        for channel in CHANNEL_NAMES:
            cached = self._latest.get(channel)
            if cached is None:
                continue
            age = now - cached.reading.created_at
            received_age = received_monotonic - cached.received_monotonic
            if (
                age > self.config.max_age_s
                or age < -self.config.future_tolerance_s
                or received_age > self.config.max_age_s
            ):
                continue
            fresh[channel] = cached
        return fresh

    @staticmethod
    def _supporting_sources(
        prediction: Prediction | None,
        fresh: Mapping[str, _ReceivedReading],
    ) -> tuple[str, ...]:
        if prediction is None:
            return tuple(fresh)
        # PolicyGate's relaxed thresholds are for agreeing channels, not merely present ones.
        return tuple(
            channel
            for channel, cached in fresh.items()
            if max(
                prediction.probabilities,
                key=prediction.probabilities.get,
            )
            == prediction.command
            and max(
                cached.reading.probabilities,
                key=cached.reading.probabilities.get,
            )
            == prediction.command
        )

    def _result(
        self,
        prediction: Prediction | None,
        fresh: Mapping[str, _ReceivedReading],
        diagnostics: dict[str, object],
    ) -> FusionResult:
        sources = self._supporting_sources(prediction, fresh)
        diagnostics["active_sources"] = list(fresh)
        diagnostics["received_monotonic"] = {
            channel: cached.received_monotonic for channel, cached in fresh.items()
        }
        return FusionResult(
            prediction=prediction,
            sources=sources,
            channel_quality={channel: cached.reading.quality for channel, cached in fresh.items()},
            diagnostics=diagnostics,
        )

    def ingest(
        self,
        reading: ChannelReading,
        *,
        now: float | None = None,
        received_monotonic: float | None = None,
        advance: bool = True,
    ) -> FusionResult:
        """Accept one reading, optionally buffering it for a later atomic ``decide`` call."""

        if not isinstance(reading, ChannelReading):
            raise TypeError("reading must be a ChannelReading")
        if not isinstance(advance, bool):
            raise TypeError("advance must be a boolean")
        wall_now = time.time() if now is None else float(now)
        mono_now = time.monotonic() if received_monotonic is None else float(received_monotonic)
        if not isfinite(wall_now) or not isfinite(mono_now):
            raise ValueError("fusion clocks must be finite")

        diagnostics: dict[str, object] = {
            "accepted": False,
            "status": "rejected",
            "channel": reading.channel,
            "sequence": reading.sequence,
            "quality": reading.quality,
            "reading_age_s": max(0.0, wall_now - reading.created_at),
            "reason": "",
        }
        reason = ""
        if not reading.valid:
            reason = "invalid_reading"
        elif reading.quality < self.config.min_quality:
            reason = "low_quality"
        elif reading.created_at > wall_now + self.config.future_tolerance_s:
            reason = "future_reading"
        elif wall_now - reading.created_at > self.config.max_age_s:
            reason = "stale_reading"
        elif reading.sequence == self._sequences[reading.channel]:
            reason = "duplicate_sequence"
        elif reading.sequence < self._sequences[reading.channel]:
            reason = "regressive_sequence"

        if reason:
            diagnostics["reason"] = reason
            return self._result(None, self._fresh(wall_now, mono_now), diagnostics)

        self._latest[reading.channel] = _ReceivedReading(reading, mono_now)
        self._sequences[reading.channel] = reading.sequence
        fresh = self._fresh(wall_now, mono_now)
        diagnostics.update(accepted=True, status="pending", reason="")
        if not advance:
            diagnostics.update(status="buffered", buffered=True)
            return self._result(None, fresh, diagnostics)
        return self._advance(fresh, wall_now, diagnostics)

    def _advance(
        self,
        fresh: Mapping[str, _ReceivedReading],
        wall_now: float,
        diagnostics: dict[str, object],
    ) -> FusionResult:
        """Advance the brain exactly once with one atomic fresh-evidence snapshot."""

        prediction = self.brain.push(
            {channel: cached.reading.brain_probabilities() for channel, cached in fresh.items()},
            wall_now,
        )
        self._add_brain_diagnostics(diagnostics)
        override = getattr(self.brain, "last_override", None)
        if override is not None:
            diagnostics["stream_override"] = override
        invalid_prediction = prediction is not None and (
            not isinstance(prediction, Prediction) or not prediction.valid
        )
        if invalid_prediction:
            diagnostics.update(status="rejected", reason="invalid_brain_prediction")
            return self._result(None, fresh, diagnostics)
        if prediction is not None:
            self._decision_sequence += 1
            diagnostics.update(status="prediction", decision_id=self._decision_sequence)
            result = self._result(prediction, fresh, diagnostics)
            self._last_decision = result
            return result
        if override == "conflict":
            diagnostics.update(status="conflict", reason="conflicting_motion")
        return self._result(None, fresh, diagnostics)

    def decide(
        self,
        *,
        now: float | None = None,
        received_monotonic: float | None = None,
    ) -> FusionResult:
        """Resolve one buffered batch without advancing once per individual channel."""

        wall_now = time.time() if now is None else float(now)
        mono_now = time.monotonic() if received_monotonic is None else float(received_monotonic)
        if not isfinite(wall_now) or not isfinite(mono_now):
            raise ValueError("fusion clocks must be finite")
        fresh = self._fresh(wall_now, mono_now)
        diagnostics: dict[str, object] = {
            "accepted": bool(fresh),
            "status": "pending",
            "reason": "" if fresh else "no_fresh_readings",
            "buffered": False,
        }
        if not fresh:
            return self._result(None, fresh, diagnostics)
        return self._advance(fresh, wall_now, diagnostics)

    def invalidate_decision(self) -> None:
        """Prevent feedback for a revoked decision or one invalidated by a learning rollback."""

        self._last_decision = None
        self._last_feedback_decision = None

    def apply_feedback(
        self, reward: float, *, decision_id: int | None = None
    ) -> dict[str, object]:
        """Apply one explicit confirm/undo to the latest emitted decision.

        Feedback changes only bounded ``ChannelReliability`` gains.  It cannot revisit an old
        decision, update twice, or touch admission limits, ``PolicyGate`` or ``SafetyGate``.
        A single active channel is deliberately insufficient for a comparative trust update.
        """

        if isinstance(reward, bool) or not isinstance(reward, (int, float)):
            raise TypeError("reward must be a number, not a boolean")
        if not isfinite(reward) or not -1.0 <= float(reward) <= 1.0:
            raise ValueError("reward must be finite and in [-1, 1]")
        if decision_id is not None and (
            isinstance(decision_id, bool) or not isinstance(decision_id, int) or decision_id < 1
        ):
            raise ValueError("decision_id must be a positive integer")

        decision = self._last_decision
        if decision is None:
            return {
                "applied": False,
                "updated": False,
                "decision_id": None,
                "reason": "no_decision",
                "channel_updates": 0,
            }
        current_id = int(decision.diagnostics["decision_id"])
        if decision_id is not None and decision_id != current_id:
            return {
                "applied": False,
                "updated": False,
                "decision_id": current_id,
                "reason": "stale_or_unknown_decision",
                "channel_updates": 0,
            }
        if self._last_feedback_decision == current_id:
            return {
                "applied": False,
                "updated": False,
                "decision_id": current_id,
                "reason": "duplicate_feedback",
                "channel_updates": self.brain.learner.updates,
            }

        active = set(decision.diagnostics["active_sources"])
        agreeing = set(decision.sources)
        learner = self.brain.learner
        before = learner.updates
        learner.update(
            float(reward),
            [channel in agreeing for channel in learner.channels],
            [channel in active for channel in learner.channels],
        )
        self._last_feedback_decision = current_id
        return {
            "applied": True,
            "updated": learner.updates > before,
            "decision_id": current_id,
            "reason": "feedback_applied" if learner.updates > before else "insufficient_channels",
            "channel_updates": learner.updates,
        }

    def push(
        self,
        reading: ChannelReading,
        *,
        now: float | None = None,
        received_monotonic: float | None = None,
    ) -> FusionResult:
        """Alias for ``ingest`` for live loops that use push-style stream terminology."""

        return self.ingest(reading, now=now, received_monotonic=received_monotonic)

    def _add_brain_diagnostics(self, diagnostics: dict[str, object]) -> None:
        result = self.brain.last_result
        if result is None:
            return
        decision_time = float(result.time_s[0])
        confidence = float(result.confidence[0])
        diagnostics.update(
            brain_decision_time_s=decision_time if isfinite(decision_time) else None,
            brain_confidence=confidence if isfinite(confidence) else None,
            brain_spikes=int(result.spikes[0]),
        )
