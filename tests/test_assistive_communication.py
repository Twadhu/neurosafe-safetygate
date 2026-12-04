from pathlib import Path

import pytest

from neurosafe.assistive_communication import (
    Board,
    CommunicationBenchmark,
    CommunicationState,
    Message,
    SuggestionCounts,
    evaluate_communication,
    load_offline_windows,
    research_suggestion,
)
from neurosafe.models import Command, Decision, Prediction, RobotContext
from neurosafe.safety_gate import SafetyGate

PILOT = Path(__file__).resolve().parents[1] / "reports/eeg-command-steering-pilot/trials.csv"


def test_confirmation_is_manual_and_visible_only_until_cleared():
    state = CommunicationState()
    assert state.confirm() == state
    preview = state.select(Message.YES)
    assert preview.pending == Message.YES and preview.confirmed is None
    confirmed = preview.confirm()
    assert confirmed.pending is None and confirmed.confirmed == Message.YES
    assert confirmed.select(Message.NO).confirmed is None
    assert confirmed.clear() == state
    assert confirmed.change_board(Board.ANSWER) == confirmed
    assert confirmed.change_board(Board.COMFORT) == CommunicationState(Board.COMFORT)
    with pytest.raises(ValueError, match="active board"):
        state.select(Message.WATER)


@pytest.mark.parametrize(
    "command, expected", [(Command.LEFT, Message.YES), (Command.RIGHT, Message.NO)]
)
def test_high_score_is_only_a_research_suggestion(command, expected):
    prediction = Prediction(command, {command: 0.92, Command.STOP: 0.08}, created_at=0)
    state = CommunicationState()
    result = research_suggestion(Board.ANSWER, prediction, RobotContext(now=0), SafetyGate())
    assert result.candidate == expected
    assert state.pending is None and state.confirmed is None


def test_restriction_stop_and_unsupported_command_never_propose_a_phrase():
    gate = SafetyGate()
    prediction = Prediction(Command.LEFT, {Command.LEFT: 0.7, Command.STOP: 0.3}, created_at=0)
    result = research_suggestion(Board.ANSWER, prediction, RobotContext(now=0), gate)
    assert result.result.decision == Decision.RESTRICT and result.candidate is None

    prediction = Prediction(Command.LEFT, {Command.LEFT: 1.0}, created_at=0)
    emergency = research_suggestion(
        Board.ANSWER, prediction, RobotContext(now=0, emergency_stop=True), gate
    )
    assert emergency.result.decision == Decision.SAFE_STOP and emergency.candidate is None

    for command in (Command.STOP, Command.FORWARD):
        prediction = Prediction(command, {command: 1.0}, created_at=0)
        result = research_suggestion(Board.ANSWER, prediction, RobotContext(now=0), gate)
        assert result.result.decision == Decision.EXECUTE and result.candidate is None


def test_replays_all_original_held_out_windows():
    windows = load_offline_windows(PILOT)
    report = evaluate_communication(windows, SafetyGate())
    assert len(windows) == 900
    assert report == CommunicationBenchmark(
        10, 450, 450, SuggestionCounts(246, 149, 126, 175), SuggestionCounts(11, 16, 11, 423)
    )


@pytest.mark.parametrize(
    "rows",
    [
        "",
        "1,4,160,BAD,REST,0.6\n",
        "1,4,160,REST,LEFT_FIST,0.2\n",
        "1,4,160,REST,LEFT_FIST,nan\n",
        "1,4,160,REST,LEFT_FIST,0.6\n1,4,160,REST,RIGHT_FIST,0.7\n",
    ],
)
def test_malformed_pilot_records_are_rejected(tmp_path, rows):
    path = tmp_path / "pilot.csv"
    path.write_text(
        "participant,run,start_sample,true_cue,predicted_cue,top_score\n" + rows, encoding="utf-8"
    )
    with pytest.raises(ValueError, match="pilot"):
        load_offline_windows(path)
