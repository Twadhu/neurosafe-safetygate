"""Contract tests for the typed, transport-independent intent-channel schema."""

from __future__ import annotations

import json
from dataclasses import replace
from math import inf, nan

import pytest

from neurosafe.intent_channels import (
    CHANNEL_NAMES,
    COMMAND_ORDER,
    SCHEMA,
    VERSION,
    ChannelReading,
    normalise_probabilities,
    stop_reading,
)
from neurosafe.models import Command, Prediction


def test_json_roundtrip_preserves_provenance_and_normalizes_probabilities():
    original = ChannelReading(
        channel="voice",
        probabilities={"LEFT": 0.6, Command.RIGHT: 0.3, "STOP": 0.1},
        created_at=1234.5,
        sequence=42,
        quality=0.75,
        valid=True,
        source_id="simulation-test",
        calibration_id="calibration-7",
        metadata={"session": "A", "simulated": True},
    )

    wire = original.to_json()
    restored = ChannelReading.from_json(wire, now=1234.5)

    assert json.loads(wire) == original.to_payload()
    assert restored.to_payload() == original.to_payload()
    assert restored == original
    assert restored.channel == "voice"
    assert restored.sequence == 42
    assert restored.quality == 0.75
    assert restored.source_id == "simulation-test"
    assert restored.calibration_id == "calibration-7"
    assert restored.metadata == {"session": "A", "simulated": True}
    assert tuple(restored.probabilities) == COMMAND_ORDER
    assert sum(restored.probabilities.values()) == pytest.approx(1.0, abs=1e-12)
    assert Prediction(Command.LEFT, restored.brain_probabilities(), restored.created_at).valid


@pytest.mark.parametrize("value", [nan, inf, -inf])
@pytest.mark.parametrize("field", ["probability", "created_at", "quality"])
def test_json_nonfinite_numbers_are_rejected_even_when_python_json_accepts_them(field, value):
    payload = ChannelReading("eeg", {Command.LEFT: 1.0}, created_at=100.0).to_payload()
    if field == "probability":
        payload["probabilities"]["LEFT"] = value
    else:
        payload[field] = value

    # json.dumps emits NaN/Infinity by default; those are still forbidden by the contract.
    encoded = json.dumps(payload, allow_nan=True)
    with pytest.raises((TypeError, ValueError)):
        ChannelReading.from_json(encoded, now=100.0)


@pytest.mark.parametrize(
    "probabilities",
    [
        {Command.LEFT: -0.01, Command.RIGHT: 1.01},
        {Command.LEFT: 1.01},
        {Command.LEFT: -1.0},
        {Command.LEFT: nan},
        {Command.LEFT: inf},
        {Command.LEFT: -inf},
        {Command.LEFT: True},
        {Command.LEFT: 0.0, Command.RIGHT: 0.0},
        {},
        {"NOT_A_COMMAND": 1.0},
    ],
)
def test_invalid_probability_vectors_are_rejected(probabilities):
    with pytest.raises((TypeError, ValueError)):
        ChannelReading("eeg", probabilities, created_at=100.0)


@pytest.mark.parametrize("quality", [-0.01, 1.01, nan, inf, -inf, True, "1"])
def test_quality_is_a_finite_unit_interval_number(quality):
    with pytest.raises((TypeError, ValueError)):
        ChannelReading("eeg", {Command.STOP: 1.0}, created_at=100.0, quality=quality)


@pytest.mark.parametrize("quality", [0.0, 1.0])
def test_quality_boundaries_are_valid(quality):
    reading = ChannelReading("eeg", {Command.STOP: 1.0}, created_at=100.0, quality=quality)
    assert reading.quality == quality


@pytest.mark.parametrize("sequence", [-1, 1.5, 1.0, True, False, "1"])
def test_sequence_must_be_a_nonnegative_integer_not_a_bool(sequence):
    with pytest.raises((TypeError, ValueError)):
        ChannelReading("eeg", {Command.STOP: 1.0}, created_at=100.0, sequence=sequence)


@pytest.mark.parametrize("sequence", [0, 1, 2**63])
def test_valid_sequence_is_preserved_over_json(sequence):
    reading = ChannelReading(
        "silent_speech", {Command.STOP: 1.0}, created_at=100.0, sequence=sequence
    )
    assert ChannelReading.from_json(reading.to_json()).sequence == sequence


def test_future_readings_rejected_beyond_tolerance_but_clock_skew_is_allowed():
    reading = ChannelReading("eeg", {Command.LEFT: 1.0}, created_at=100.04)

    assert ChannelReading.from_json(reading.to_json(), now=100.0) == reading
    assert reading.age_s(100.0) == 0.0

    too_late = replace(reading, created_at=100.06)
    with pytest.raises(ValueError, match="future"):
        ChannelReading.from_json(too_late.to_json(), now=100.0)
    with pytest.raises(ValueError, match="future"):
        too_late.validate_timestamp(100.0, future_tolerance_s=0.0)


def test_timestamp_validation_rejects_nonfinite_clock_and_negative_tolerance():
    reading = stop_reading("eeg", now=100.0)
    for now in (nan, inf, -inf):
        with pytest.raises(ValueError):
            reading.validate_timestamp(now)
    with pytest.raises(ValueError, match="non-negative"):
        reading.validate_timestamp(100.0, future_tolerance_s=-0.01)


def test_normalization_is_complete_ordered_and_does_not_mutate_input():
    source = {"LEFT": 0.25, "STOP": 0.75}
    normalized = normalise_probabilities(source)

    assert source == {"LEFT": 0.25, "STOP": 0.75}
    assert tuple(normalized) == COMMAND_ORDER
    assert set(normalized) == set(Command)
    assert all(isinstance(command, Command) for command in normalized)
    assert normalized == {
        Command.LEFT: 0.25,
        Command.RIGHT: 0.0,
        Command.FORWARD: 0.0,
        Command.BACK: 0.0,
        Command.STOP: 0.75,
    }
    assert sum(normalized.values()) == 1.0


def test_every_supported_channel_has_the_same_complete_normalization_contract():
    for channel in CHANNEL_NAMES:
        reading = ChannelReading(channel, {Command.FORWARD: 2 / 3, Command.STOP: 1 / 3})
        assert tuple(reading.probabilities) == COMMAND_ORDER
        assert len(reading.probabilities) == len(Command) == 5
        assert sum(reading.probabilities.values()) == 1.0
        assert reading.to_payload()["schema"] == SCHEMA
        assert reading.to_payload()["version"] == VERSION
