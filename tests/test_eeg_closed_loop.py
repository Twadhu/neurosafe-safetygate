import csv
from math import pi

import pytest

from neurosafe.embodied.eeg_closed_loop import (
    DEFAULT_TRIALS,
    PERFECT,
    POLICIES,
    RecordedIntent,
    Trial,
    eeg_context_study,
    load_trials,
)
from neurosafe.embodied.world import Pose
from neurosafe.models import Command


def _trials(participant=1):
    out = []
    for cue in ("REST", "LEFT_FIST", "RIGHT_FIST"):
        for i in range(4):
            decisions = {
                "always_hold": Command.STOP,
                "forced_binary_motion": Command.LEFT if i % 2 else Command.RIGHT,
                "three_class_argmax": Command.LEFT,
                "three_class_abstention": Command.STOP,
            }
            out.append(Trial(participant, cue, 0.7, decisions))
    return out


def test_recorded_file_loads_and_is_complete():
    trials = load_trials(DEFAULT_TRIALS)
    assert len(trials) == 900
    assert {t.participant for t in trials} == set(range(1, 11))
    assert all(0.0 <= t.top_score <= 1.0 for t in trials)


@pytest.mark.parametrize("edit", ["bad_cue", "bad_score", "bad_decision", "missing_column"])
def test_malformed_file_is_rejected_whole(tmp_path, edit):
    with DEFAULT_TRIALS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))[:10]
    fields = list(rows[0])
    if edit == "bad_cue":
        rows[3]["true_cue"] = "JUMP"
    elif edit == "bad_score":
        rows[3]["top_score"] = "nan"
    elif edit == "bad_decision":
        rows[3]["forced_binary_motion"] = "SPIN"
    else:
        fields.remove("top_score")
        for row in rows:
            row.pop("top_score")
    path = tmp_path / "t.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        load_trials(path)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("participant,true_cue,top_score\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_trials(path)


def test_need_points_toward_the_waypoint():
    pose = Pose(0.0, 0.0, 0.0)
    assert RecordedIntent.need(pose, ((1.0, 1.0),), (5.0, 0.0)) == Command.LEFT
    assert RecordedIntent.need(pose, ((1.0, -1.0),), (5.0, 0.0)) == Command.RIGHT
    assert RecordedIntent.need(pose, (), (1.0, -1.0)) == Command.RIGHT
    assert RecordedIntent.need(Pose(0.0, 0.0, pi / 2), ((1.0, 1.0),), (0, 0)) == Command.RIGHT


def test_decision_is_valid_for_half_a_second_then_holds():
    source = RecordedIntent(_trials(), "forced_binary_motion", 1, seed=3)
    first, score = source.sample(0.0, Command.LEFT)
    assert first in (Command.LEFT, Command.RIGHT) and score == 0.7
    assert source.sample(0.4, Command.LEFT)[0] == first
    assert source.sample(0.5, Command.LEFT)[0] == Command.STOP
    assert source.sample(1.9, Command.LEFT)[0] == Command.STOP
    assert source.sample(2.0, Command.LEFT)[0] in (Command.LEFT, Command.RIGHT)
    assert sum(source.decisions.values()) == 2


def test_policies_are_counted_against_the_wish_at_decision_time():
    hold = RecordedIntent(_trials(), "always_hold", 1, seed=1)
    for slot in range(5):
        assert hold.sample(slot * 2.0, Command.LEFT) == (Command.STOP, 0.0)
    assert hold.decisions == {"hold": 5, "correct": 0, "wrong": 0}
    perfect = RecordedIntent(_trials(), PERFECT, 1, seed=1)
    perfect.sample(0.0, Command.RIGHT)
    perfect.sample(2.0, Command.LEFT)
    assert perfect.decisions == {"hold": 0, "correct": 2, "wrong": 0}
    # the wish changing inside a window does not rewrite the decision already counted
    perfect.sample(2.1, Command.RIGHT)
    assert sum(perfect.decisions.values()) == 2


def test_same_seed_same_decisions_and_validation():
    a = RecordedIntent(_trials(), "forced_binary_motion", 1, seed=9)
    b = RecordedIntent(_trials(), "forced_binary_motion", 1, seed=9)
    seq = [(a.sample(s * 2.0, Command.LEFT), b.sample(s * 2.0, Command.LEFT)) for s in range(12)]
    assert all(x == y for x, y in seq)
    with pytest.raises(ValueError):
        RecordedIntent(_trials(), "nope", 1, seed=0)
    with pytest.raises(ValueError):
        RecordedIntent(_trials(), "always_hold", 1, seed=0, valid_seconds=0.0)
    with pytest.raises(ValueError):
        RecordedIntent(_trials(), "always_hold", 1, seed=0, trial_seconds=float("nan"))
    with pytest.raises(ValueError):
        RecordedIntent(_trials(participant=2), "always_hold", 1, seed=0)
    assert set(POLICIES) == {"always_hold", "forced_binary_motion", "three_class_argmax",
                             "three_class_abstention"}


def test_study_is_deterministic_and_structured():
    trials = load_trials()
    kwargs = {"seeds": (6000,), "families": ("recurring",), "profiles": ("ideal",),
              "policies": ("always_hold", PERFECT), "trials": trials}
    first = eeg_context_study(**kwargs)
    second = eeg_context_study(**kwargs)
    assert first["runs"] == second["runs"]
    cell = first["aggregate"]["ideal"]
    assert set(cell) == {"autonomous", "always_hold", PERFECT}
    assert cell["always_hold"]["contextual"]["completed"] == 0
    assert cell["always_hold"]["contextual"]["hold_share"] == 1.0
    assert cell[PERFECT]["contextual"]["steer_accuracy"] == 1.0
    assert cell["autonomous"]["contextual"]["decisions"] == 0
    assert all(r["collisions"] == 0 for r in first["runs"])
    assert "Not live EEG" in first["limitations"]


@pytest.mark.parametrize("seeds", [(), (6000, 6000)])
def test_study_rejects_bad_seeds(seeds):
    with pytest.raises(ValueError):
        eeg_context_study(seeds=seeds)
