import json
from pathlib import Path

import pytest

from neurosafe.intent_channels import CHANNEL_NAMES, ChannelReading
from neurosafe.models import Command
from neurosafe.simulated_intent_sources import (
    SCENARIOS,
    SimulatedIntentSources,
    generate_scenario,
)

ROOT = Path(__file__).resolve().parents[1]


def emitted(readings):
    return [reading for reading in readings.values() if reading is not None]


def by_phase(source, phase, now=100.0):
    while True:
        readings = source.next_readings(now)
        if not readings:
            raise AssertionError(f"phase {phase!r} not found")
        if any(
            reading is not None and reading.metadata["phase"] == phase
            for reading in readings.values()
        ):
            return readings


def test_default_agreement_is_reproducible_and_has_rest_bookends():
    options = {"seed": 42, "start_time": 1000.0, "period_seconds": 0.4}
    first = list(generate_scenario(**options))
    second = list(generate_scenario(**options))

    assert [[reading.to_payload() if reading else None for reading in frame.values()]
            for frame in first] == [
        [reading.to_payload() if reading else None for reading in frame.values()]
        for frame in second
    ]
    assert len(first) == 10
    for index, frame in enumerate(first):
        assert tuple(frame) == CHANNEL_NAMES
        assert all(isinstance(reading, ChannelReading) for reading in emitted(frame))
        assert {reading.sequence for reading in emitted(frame)} == {index}
        assert {reading.created_at for reading in emitted(frame)} == {1000.0 + index * 0.4}
        for reading in emitted(frame):
            assert reading.valid and reading.quality >= 0.5
            assert reading.probabilities[Command.BACK] == 0.0
            assert sum(reading.probabilities.values()) == pytest.approx(1.0)
            assert "linear" not in reading.to_payload()
            assert "angular" not in reading.to_payload()

    for frame in first[:2] + first[-2:]:
        assert all(reading.probabilities[Command.STOP] == 1.0 for reading in emitted(frame))
    for frame in first[2:-2]:
        assert all(
            max(reading.probabilities, key=reading.probabilities.get) is Command.FORWARD
            for reading in emitted(frame)
        )


def test_rest_and_disagreement_cover_clean_and_conflicting_multichannel_evidence():
    rest = SimulatedIntentSources("REST").next_readings(10.0)
    assert all(reading.probabilities[Command.STOP] == 1.0 for reading in emitted(rest))

    conflict = by_phase(SimulatedIntentSources("disagreement"), "disagreement")
    leaders = {
        channel: max(reading.probabilities, key=reading.probabilities.get)
        for channel, reading in conflict.items()
    }
    assert leaders == {
        "eeg": Command.LEFT,
        "voice": Command.RIGHT,
        "silent_speech": Command.STOP,
    }


def test_noise_is_seeded_low_quality_and_preserves_probability_invariants():
    clean = by_phase(SimulatedIntentSources("agreement", seed=7), "agreement")
    noisy_one = by_phase(SimulatedIntentSources("noise", seed=7), "noise")
    noisy_same = by_phase(SimulatedIntentSources("noise", seed=7), "noise")
    noisy_other = by_phase(SimulatedIntentSources("noise", seed=8), "noise")

    assert [r.to_payload() for r in emitted(noisy_one)] == [
        r.to_payload() for r in emitted(noisy_same)
    ]
    assert [dict(r.probabilities) for r in emitted(noisy_one)] != [
        dict(r.probabilities) for r in emitted(noisy_other)
    ]
    for channel, reading in noisy_one.items():
        assert reading.valid
        assert 0.0 <= reading.quality < 0.5
        assert reading.probabilities[Command.FORWARD] == pytest.approx(0.55)
        assert reading.probabilities[Command.FORWARD] < clean[channel].probabilities[
            Command.FORWARD
        ]
        assert sum(reading.probabilities.values()) == pytest.approx(1.0)


def test_dropouts_are_explicit_absence_without_changing_other_channel_types():
    source = SimulatedIntentSources("dropouts")
    single = by_phase(source, "dropout_eeg")
    assert single["eeg"] is None
    assert isinstance(single["voice"], ChannelReading)
    assert isinstance(single["silent_speech"], ChannelReading)

    source.next_readings(100.0)  # voice dropout
    source.next_readings(100.0)  # silent-speech dropout
    absent = source.next_readings(100.0)  # all three dropped; there is no reading metadata to find
    assert set(absent) == set(CHANNEL_NAMES)
    assert all(reading is None for reading in absent.values())
    assert source.next_sequence == 6  # Dropped frames still consume their deterministic instant.


@pytest.mark.parametrize(
    ("scenario", "phase", "offset"),
    [("stale", "stale", -5.0), ("future", "future", 5.0)],
)
def test_timestamp_faults_are_deliberate_and_reproducible(scenario, phase, offset):
    readings = by_phase(SimulatedIntentSources(scenario), phase, now=100.0)
    for reading in emitted(readings):
        assert reading.valid
        assert reading.created_at == 100.0 + offset
        assert reading.metadata["fault"] == phase
        assert ChannelReading.from_json(reading.to_json()).to_payload() == reading.to_payload()


def test_corrupt_frames_are_invalid_stop_only_never_invalid_motion():
    readings = by_phase(SimulatedIntentSources("corrupt"), "corrupt")
    for reading in emitted(readings):
        assert not reading.valid
        assert reading.quality == 0.0
        assert reading.metadata["reason"] == "corrupt_frame"
        assert reading.probabilities[Command.STOP] == 1.0
        assert all(
            probability == 0.0
            for command, probability in reading.probabilities.items()
            if command is not Command.STOP
        )


def test_fault_injection_covers_every_transport_and_decoder_fault():
    source = SimulatedIntentSources("fault_injection", seed=5)
    frames = list(generate_scenario("fault_injection", seed=5, start_time=50.0))
    phases = {
        reading.metadata["phase"]
        for frame in frames
        for reading in emitted(frame)
    }
    assert {"rest", "agreement", "disagreement", "noise", "stale", "future", "corrupt"} <= phases
    assert any(reading is None for frame in frames for reading in frame.values())

    # The stateful player has the same trace as the functional generator.
    replay = []
    while not source.finished:
        replay.append(source.next_readings(50.0 + 0.5 * len(replay)))
    replay.pop()  # Finite exhaustion is an empty result, not another scenario frame.
    assert [[r.to_payload() if r else None for r in frame.values()] for frame in replay] == [
        [r.to_payload() if r else None for r in frame.values()] for frame in frames
    ]


def test_loop_repeats_clean_trace_with_monotonic_sequences_and_fresh_timestamps():
    source = SimulatedIntentSources("rest", seed=3, loop=True)
    frames = [source.next_readings(20.0 + index * 0.5) for index in range(10)]

    assert [frame["eeg"].sequence for frame in frames] == list(range(10))
    assert [frame["eeg"].created_at for frame in frames] == [
        20.0 + index * 0.5 for index in range(10)
    ]
    assert source.cycle == 2
    for index in range(4):
        assert frames[index]["eeg"].probabilities == frames[index + 4]["eeg"].probabilities
        assert frames[index]["eeg"].metadata["cycle"] + 1 == frames[index + 4]["eeg"].metadata[
            "cycle"
        ]


def test_explicit_stop_finishes_source_and_uses_next_sequence_after_dropout():
    source = SimulatedIntentSources("dropouts", seed=2)
    for _ in range(6):
        source.next_readings(100.0)
    expected_sequence = source.next_sequence
    stops = source.stop_readings(500.0, reason="test_shutdown")

    assert source.finished
    assert source.next_readings(501.0) == {}
    assert set(stops) == set(CHANNEL_NAMES)
    for reading in stops.values():
        assert isinstance(reading, ChannelReading)
        assert reading.valid and reading.quality == 1.0
        assert reading.sequence == expected_sequence
        assert reading.created_at == 500.0
        assert reading.metadata == {
            "simulated": True,
            "scenario": "dropouts",
            "phase": "rest",
            "reason": "test_shutdown",
            "explicit_stop": True,
        }
        assert reading.probabilities[Command.STOP] == 1.0


def test_all_scripts_are_finite_independent_players():
    assert set(SCENARIOS) == {
        "rest",
        "agreement",
        "disagreement",
        "noise",
        "dropouts",
        "stale",
        "future",
        "corrupt",
        "fault_injection",
    }
    for scenario in SCENARIOS:
        source = SimulatedIntentSources(scenario)
        assert list(generate_scenario(scenario, start_time=1.0))
        assert not source.finished  # Independent players do not share mutable scenario state.
        while source.next_readings(1.0):
            pass
        assert source.finished and source.next_readings(1.0) == {}


@pytest.mark.parametrize("scenario", ["", "unknown", "agreeement", None])
def test_unknown_scenarios_fail_before_any_reading_is_created(scenario):
    with pytest.raises(ValueError):
        SimulatedIntentSources(scenario)


@pytest.mark.parametrize("period", [0.0, -1.0, float("nan"), float("inf"), True])
def test_generator_rejects_nonpositive_or_nonfinite_periods(period):
    with pytest.raises((TypeError, ValueError)):
        list(generate_scenario(period_seconds=period))


def test_ros_config_defaults_to_clean_finite_nonlooping_agreement():
    config = json.loads((ROOT / "config" / "simulated_sources.json").read_text(encoding="utf-8"))
    assert config == {
        "scenario": "agreement",
        "seed": 42,
        "period_seconds": 0.4,
        "loop": False,
    }
    source = SimulatedIntentSources(config["scenario"], seed=config["seed"], loop=config["loop"])
    assert source.scenario == "agreement"
    assert not source.loop
