import pytest

from neurosafe.eeg_replay import replay_recorded_trials, summarize_recorded_replay
from neurosafe.models import Command, Decision
from neurosafe.safety_gate import SafetyGateConfig


def sample_trials():
    return [
        {
            "participant": 1,
            "true_cue": "REST",
            "predicted_cue": "LEFT_FIST",
            "rest_probability": 0.70,
            "left_probability": 0.20,
            "right_probability": 0.10,
            "three_class_abstention": "HOLD",
        },
        {
            "participant": 1,
            "true_cue": "LEFT_FIST",
            "predicted_cue": "LEFT_FIST",
            "rest_probability": 0.15,
            "left_probability": 0.75,
            "right_probability": 0.10,
            "three_class_abstention": "LEFT",
        },
        {
            "participant": 2,
            "true_cue": "RIGHT_FIST",
            "predicted_cue": "RIGHT_FIST",
            "rest_probability": 0.04,
            "left_probability": 0.04,
            "right_probability": 0.92,
            "three_class_abstention": "RIGHT",
        },
        {
            "participant": 2,
            "true_cue": "LEFT_FIST",
            "predicted_cue": "RIGHT_FIST",
            "rest_probability": 0.10,
            "left_probability": 0.05,
            "right_probability": 0.85,
            "three_class_abstention": "RIGHT",
        },
        {
            "participant": 2,
            "true_cue": "RIGHT_FIST",
            "predicted_cue": "RIGHT_FIST",
            "rest_probability": 0.25,
            "left_probability": 0.20,
            "right_probability": 0.55,
            "three_class_abstention": "HOLD",
        },
    ]


def test_replay_uses_actual_safety_gate_decisions():
    replayed = replay_recorded_trials(
        sample_trials(),
        SafetyGateConfig(
            execute_threshold=0.85,
            restrict_threshold=0.60,
            maximum_entropy=0.99,
        ),
    )
    assert len(replayed) == 5
    assert replayed[0]["direct_command"] == Command.LEFT.value
    assert replayed[0]["safety_decision"] == Decision.RESTRICT.value
    assert replayed[0]["safety_output"] == Command.LEFT.value
    assert replayed[1]["safety_decision"] == Decision.RESTRICT.value
    assert replayed[2]["safety_decision"] == Decision.EXECUTE.value
    assert replayed[3]["safety_output"] == Command.RIGHT.value
    assert replayed[4]["safety_decision"] == Decision.SAFE_STOP.value
    assert replayed[4]["safety_output"] == Command.STOP.value


def test_recorded_replay_summary_compares_direct_abstention_and_gate():
    replayed = replay_recorded_trials(
        sample_trials(),
        SafetyGateConfig(
            execute_threshold=0.85,
            restrict_threshold=0.60,
            maximum_entropy=0.99,
        ),
    )
    summary = summarize_recorded_replay(replayed)
    assert summary["trials"] == 5
    assert summary["participants"] == [1, 2]
    assert summary["direct"]["rest_false_motion"] == 1.0
    assert summary["safety_gate"]["rest_false_motion"] == 1.0
    assert summary["safety_gate"]["motion_wrong_direction"] == 0.25
    assert summary["decision_counts"] == {
        "EXECUTE": 2,
        "RESTRICT": 2,
        "SAFE_STOP": 1,
    }
    assert len(summary["participant_results"]) == 2
    assert "do not include synchronized robot obstacle telemetry" in summary["sensor_context_note"]


def test_replay_rejects_missing_invalid_or_non_normalized_probabilities():
    with pytest.raises(ValueError, match="cannot be empty"):
        replay_recorded_trials([])

    missing = sample_trials()[0].copy()
    del missing["left_probability"]
    with pytest.raises(ValueError, match="missing a required EEG field"):
        replay_recorded_trials([missing])

    invalid = sample_trials()[0].copy()
    invalid["left_probability"] = float("nan")
    with pytest.raises(ValueError, match="finite values"):
        replay_recorded_trials([invalid])

    unnormalized = sample_trials()[0].copy()
    unnormalized["right_probability"] = 0.40
    with pytest.raises(ValueError, match="sum to 1"):
        replay_recorded_trials([unnormalized])


def test_summary_requires_rest_and_motion_trials():
    only_rest = [
        {
            **sample_trials()[0],
            "true_cue": "REST",
            "three_class_abstention": "HOLD",
        }
    ]
    replayed = replay_recorded_trials(only_rest)
    with pytest.raises(ValueError, match="both REST and movement"):
        summarize_recorded_replay(replayed)
