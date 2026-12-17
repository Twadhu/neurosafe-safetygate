"""Transport-independent admission, caching and StreamingBrain fusion tests."""

from __future__ import annotations

from dataclasses import replace

import pytest

from neurosafe.fusion_runtime import FusionConfig, FusionRuntime
from neurosafe.intent_channels import CHANNEL_NAMES, ChannelReading, prediction_payload
from neurosafe.models import Command, Prediction
from neurosafe.spiking_brain import COMMANDS


class FakeBrain:
    def __init__(self, decisions=()):
        self.channels = CHANNEL_NAMES
        self.calls = []
        self.decisions = list(decisions)
        self.last_result = None

    def push(self, readings, now):
        self.calls.append((readings, now))
        return self.decisions.pop(0) if self.decisions else None


def probabilities(command: Command, confidence: float = 0.9) -> dict[Command, float]:
    rest = (1.0 - confidence) / (len(COMMANDS) - 1)
    return {candidate: confidence if candidate == command else rest for candidate in COMMANDS}


def reading(
    channel: str = "eeg",
    command: Command = Command.LEFT,
    *,
    created_at: float = 100.0,
    sequence: int = 1,
    quality: float = 0.9,
    valid: bool = True,
) -> ChannelReading:
    return ChannelReading(
        channel,
        probabilities(command),
        created_at=created_at,
        sequence=sequence,
        quality=quality,
        valid=valid,
        source_id="test-simulation",
    )


def decided(command: Command = Command.LEFT, now: float = 100.0) -> Prediction:
    return Prediction(command, probabilities(command, 0.8), now)


def test_latest_readings_feed_brain_and_prediction_keeps_provenance():
    brain = FakeBrain([None, decided(now=100.1)])
    runtime = FusionRuntime(brain, FusionConfig(min_quality=0.6, max_age_s=1.0))

    pending = runtime.ingest(reading(), now=100.0, received_monotonic=10.0)
    result = runtime.ingest(
        reading("voice", created_at=100.1, sequence=4, quality=0.8),
        now=100.1,
        received_monotonic=10.1,
    )

    assert pending.status == "pending" and pending.accepted
    assert pending.prediction is None and pending.sources == ("eeg",)
    assert list(brain.calls[0][0]) == ["eeg"]
    assert list(brain.calls[1][0]) == ["eeg", "voice"]
    assert result.status == "prediction" and result.prediction == decided(now=100.1)
    assert result.sources == ("eeg", "voice")
    assert result.channel_quality == {"eeg": 0.9, "voice": 0.8}
    assert result.diagnostics["received_monotonic"] == {"eeg": 10.0, "voice": 10.1}
    payload = prediction_payload(
        result.prediction, sources=result.sources, channel_quality=result.channel_quality
    )
    assert payload["sources"] == ["eeg", "voice"]
    assert payload["channel_quality"] == {"eeg": 0.9, "voice": 0.8}


@pytest.mark.parametrize(
    ("candidate", "reason"),
    [
        (replace(reading(), valid=False), "invalid_reading"),
        (replace(reading(), quality=0.2), "low_quality"),
        (replace(reading(), created_at=99.0), "stale_reading"),
        (replace(reading(), created_at=101.0), "future_reading"),
    ],
)
def test_rejected_readings_never_reach_brain(candidate, reason):
    brain = FakeBrain([decided()])
    runtime = FusionRuntime(brain, FusionConfig(min_quality=0.5, max_age_s=0.75))

    result = runtime.ingest(candidate, now=100.0, received_monotonic=10.0)

    assert not result.accepted and result.prediction is None
    assert result.status == "rejected" and result.diagnostics["reason"] == reason
    assert brain.calls == []


def test_duplicate_and_regressive_sequences_do_not_replace_latest_or_advance_brain():
    brain = FakeBrain()
    runtime = FusionRuntime(brain)
    runtime.ingest(reading(sequence=7, quality=0.8), now=100.0, received_monotonic=10.0)

    for sequence, reason in ((7, "duplicate_sequence"), (6, "regressive_sequence")):
        result = runtime.ingest(
            reading(sequence=sequence, quality=0.99),
            now=100.1,
            received_monotonic=10.1,
        )
        assert result.diagnostics["reason"] == reason
        assert result.channel_quality == {"eeg": 0.8}

    assert len(brain.calls) == 1
    newer = runtime.ingest(reading(sequence=8, quality=0.85), now=100.2, received_monotonic=10.2)
    assert newer.accepted and newer.channel_quality == {"eeg": 0.85}
    assert len(brain.calls) == 2


def test_cached_readings_expire_by_wall_age_and_monotonic_receive_age():
    brain = FakeBrain()
    runtime = FusionRuntime(brain, FusionConfig(max_age_s=0.75))
    runtime.ingest(reading(), now=100.0, received_monotonic=10.0)

    # EEG is only 0.2 wall seconds old, but has been cached for 1.0 monotonic second.
    result = runtime.ingest(
        reading("voice", created_at=100.2, sequence=1),
        now=100.2,
        received_monotonic=11.0,
    )
    assert result.sources == ("voice",)
    assert result.channel_quality == {"voice": 0.9}
    assert list(brain.calls[-1][0]) == ["voice"]


def test_only_channels_supporting_decision_relax_policy_provenance():
    brain = FakeBrain([None, decided(Command.LEFT)])
    runtime = FusionRuntime(brain)
    runtime.ingest(reading("eeg", Command.LEFT), now=100.0, received_monotonic=10.0)
    result = runtime.ingest(reading("voice", Command.RIGHT), now=100.0, received_monotonic=10.0)

    assert result.diagnostics["active_sources"] == ["eeg", "voice"]
    assert result.sources == ("eeg",)
    assert set(result.channel_quality) == {"eeg", "voice"}


def test_real_streaming_brain_integration_is_simulation_only():
    runtime = FusionRuntime(seed=2)
    result = None
    for sequence in range(1, 7):
        now = 100.0 + sequence * 0.05
        result = runtime.ingest(
            reading(created_at=now, sequence=sequence),
            now=now,
            received_monotonic=10.0 + sequence * 0.05,
        )
        if result.prediction is not None:
            break

    assert result is not None and result.prediction is not None
    assert result.prediction.command == Command.LEFT and result.prediction.valid
    assert result.sources == ("eeg",)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_quality": -0.1},
        {"min_quality": 1.1},
        {"max_age_s": 0.0},
        {"max_age_s": float("nan")},
        {"future_tolerance_s": -0.1},
    ],
)
def test_configuration_rejects_unsafe_or_nonfinite_limits(kwargs):
    with pytest.raises(ValueError):
        FusionConfig(**kwargs)
