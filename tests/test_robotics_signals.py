import pytest

from neurosafe.robotics.signals import (
    SignalEvent,
    SignalSequence,
    load_physionet_pilot,
    load_signal_csv,
    load_signal_json,
    sequence_from_dict,
)


def test_json_signal_loads_and_normalizes_recorded_commands():
    sequence = load_signal_json(
        b'{"id":"demo","name":"Demo","events":['
        b'{"timestamp_s":0,"intent":"LEFT_FIST","confidence":0.9},'
        b'{"timestamp_s":1,"intent":"REST","confidence":0.99}]}'
    )
    assert sequence.signal_id == "demo"
    assert [event.intent for event in sequence.events] == ["CLOSE_LEFT_HAND", "REST"]
    assert sequence.duration_s == pytest.approx(1.65)


def test_signal_rejects_out_of_order_and_duplicate_timestamps():
    with pytest.raises(ValueError, match="sorted"):
        SignalSequence(
            "bad",
            "Bad",
            "",
            "test",
            (SignalEvent(1, "HOLD"), SignalEvent(0, "HOLD")),
        )
    with pytest.raises(ValueError, match="same timestamp"):
        SignalSequence(
            "bad",
            "Bad",
            "",
            "test",
            (SignalEvent(0, "HOLD"), SignalEvent(0, "HOLD")),
        )


def test_signal_rejects_unknown_intent_and_invalid_confidence():
    with pytest.raises(ValueError, match="Unsupported intent"):
        SignalEvent(0, "MOVE_THE_ROBOT")
    with pytest.raises(ValueError, match="between 0 and 1"):
        SignalEvent(0, "HOLD", confidence=1.5)


def test_csv_import_handles_sample_counter_reset_between_runs():
    csv_text = (
        "run,start_sample,true_cue,three_class_abstention,top_score\n"
        "4,100,LEFT_FIST,LEFT,0.91\n"
        "4,260,REST,HOLD,0.88\n"
        "8,100,RIGHT_FIST,RIGHT,0.93\n"
    )
    sequence = load_signal_csv(csv_text, sampling_rate_hz=160)
    assert [event.intent for event in sequence.events] == [
        "CLOSE_LEFT_HAND",
        "HOLD",
        "CLOSE_RIGHT_HAND",
    ]
    assert sequence.events[0].timestamp_s < sequence.events[1].timestamp_s
    assert sequence.events[1].timestamp_s < sequence.events[2].timestamp_s


def test_physionet_adapter_replays_one_participant_and_keeps_source_labels(tmp_path):
    path = tmp_path / "trials.csv"
    path.write_text(
        "participant,run,start_sample,true_cue,top_score,three_class_abstention\n"
        "1,4,100,LEFT_FIST,0.92,LEFT\n"
        "1,4,260,REST,0.85,HOLD\n"
        "1,8,100,RIGHT_FIST,0.90,RIGHT\n"
        "2,4,100,RIGHT_FIST,0.99,RIGHT\n",
        encoding="utf-8",
    )
    sequence = load_physionet_pilot(path, participant=1)
    assert len(sequence.events) == 3
    assert sequence.source_type == "recorded_eeg_predictions"
    assert [event.intent for event in sequence.events] == [
        "CLOSE_LEFT_HAND",
        "HOLD",
        "CLOSE_RIGHT_HAND",
    ]
    assert [event.true_label for event in sequence.events] == [
        "LEFT_FIST",
        "REST",
        "RIGHT_FIST",
    ]
    assert sequence.events[0].timestamp_s < sequence.events[1].timestamp_s
    assert sequence.events[1].timestamp_s < sequence.events[2].timestamp_s


def test_sequence_from_dict_requires_events():
    with pytest.raises(TypeError, match="events must be an array"):
        sequence_from_dict({"signal_id": "empty"})
