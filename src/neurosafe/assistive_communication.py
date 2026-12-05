"""Communication-board state and offline evaluation using the original SafetyGate."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path

from .models import Command, Decision, Prediction, RobotContext, SafetyResult
from .safety_gate import SafetyGate


class Message(str, Enum):
    YES = "yes"
    NO = "no"
    WATER = "water"
    REPOSITION = "reposition"
    CONTACT = "contact"
    REST = "rest"
    PAIN = "pain"
    TOILET = "toilet"


class Board(str, Enum):
    ANSWER = "answer"
    COMFORT = "comfort"
    SUPPORT = "support"
    CARE = "care"


BOARD_MESSAGES = {
    Board.ANSWER: (Message.YES, Message.NO),
    Board.COMFORT: (Message.WATER, Message.REPOSITION),
    Board.SUPPORT: (Message.CONTACT, Message.REST),
    Board.CARE: (Message.PAIN, Message.TOILET),
}


@dataclass(frozen=True)
class CommunicationState:
    """A selection is a preview until there is an explicit confirmation."""

    board: Board = Board.ANSWER
    pending: Message | None = None
    confirmed: Message | None = None

    def change_board(self, board: Board) -> CommunicationState:
        if board == self.board:
            return self
        return CommunicationState(board=board)

    def select(self, message: Message) -> CommunicationState:
        if message not in BOARD_MESSAGES[self.board]:
            raise ValueError("Choose a message on the active board")
        return replace(self, pending=message, confirmed=None)

    def confirm(self) -> CommunicationState:
        if self.pending is None:
            return self
        return replace(self, confirmed=self.pending, pending=None)

    def clear(self) -> CommunicationState:
        return CommunicationState(board=self.board)


@dataclass(frozen=True)
class ResearchSuggestion:
    """An offline candidate for review, separate from the communication board."""

    candidate: Message | None
    result: SafetyResult


def research_suggestion(
    board: Board, prediction: Prediction, context: RobotContext, gate: SafetyGate
) -> ResearchSuggestion:
    result = gate.evaluate(prediction, context)
    candidate = None
    if result.decision == Decision.EXECUTE:
        options = dict(zip((Command.LEFT, Command.RIGHT), BOARD_MESSAGES[board], strict=True))
        candidate = options.get(result.output_command)
    return ResearchSuggestion(candidate=candidate, result=result)


@dataclass(frozen=True)
class ReplayWindow:
    participant: int
    run: int
    start_sample: int
    expected: Command
    prediction: Prediction


_CUE_COMMAND = {"REST": Command.STOP, "LEFT_FIST": Command.LEFT, "RIGHT_FIST": Command.RIGHT}
_MOVEMENT = (Command.LEFT, Command.RIGHT)


def load_offline_windows(path: str | Path) -> tuple[ReplayWindow, ...]:
    """Read the existing pilot report without refitting or resplitting the model.

    The report contains the top score only. Spread the remaining mass uniformly
    over the other classes to evaluate the gate at maximum compatible entropy.
    """
    windows: list[ReplayWindow] = []
    seen: set[tuple[int, int, int]] = set()
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=2):
            try:
                metadata = (int(row["participant"]), int(row["run"]), int(row["start_sample"]))
                expected = _CUE_COMMAND[row["true_cue"]]
                command = _CUE_COMMAND[row["predicted_cue"]]
                score = float(row["top_score"])
                if not 1 / 3 - 1e-12 <= score <= 1 or metadata in seen:
                    raise ValueError("Invalid top score or duplicate window")
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"Invalid pilot record on CSV line {number}") from exc

            seen.add(metadata)
            probabilities = {key: (1 - score) / 2 for key in _CUE_COMMAND.values()}
            probabilities[command] = score
            windows.append(
                ReplayWindow(*metadata, expected, Prediction(command, probabilities, created_at=0))
            )
    if not windows:
        raise ValueError("The pilot report contains no windows")
    return tuple(windows)


@dataclass(frozen=True)
class SuggestionCounts:
    false_at_rest: int
    correct_during_motion: int
    wrong_during_motion: int
    held_during_motion: int


@dataclass(frozen=True)
class CommunicationBenchmark:
    participants: int
    rest_windows: int
    motion_windows: int
    direct: SuggestionCounts
    gated: SuggestionCounts


def evaluate_communication(
    windows: tuple[ReplayWindow, ...], gate: SafetyGate
) -> CommunicationBenchmark:
    """Compare offline candidate suggestions. This never confirms a board message."""
    direct: list[Command] = []
    gated: list[Command] = []
    no_fault = RobotContext(now=0)
    for window in windows:
        predicted = window.prediction.command
        direct.append(predicted if predicted in _MOVEMENT else Command.STOP)
        suggestion = research_suggestion(Board.ANSWER, window.prediction, no_fault, gate)
        gated.append(predicted if suggestion.candidate is not None else Command.STOP)

    def count(outputs: list[Command]) -> SuggestionCounts:
        pairs = list(zip((window.expected for window in windows), outputs, strict=True))
        return SuggestionCounts(
            false_at_rest=sum(label == Command.STOP and cmd in _MOVEMENT for label, cmd in pairs),
            correct_during_motion=sum(label in _MOVEMENT and label == cmd for label, cmd in pairs),
            wrong_during_motion=sum(
                label in _MOVEMENT and cmd in _MOVEMENT and label != cmd for label, cmd in pairs
            ),
            held_during_motion=sum(
                label in _MOVEMENT and cmd == Command.STOP for label, cmd in pairs
            ),
        )

    rest = sum(window.expected == Command.STOP for window in windows)
    return CommunicationBenchmark(
        participants=len({window.participant for window in windows}),
        rest_windows=rest,
        motion_windows=len(windows) - rest,
        direct=count(direct),
        gated=count(gated),
    )
