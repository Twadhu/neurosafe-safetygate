"""Replay real, cue-aligned EEG predictions through the NeuroSafe SafetyGate."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from math import isfinite

from .models import Command, Prediction, RobotContext
from .safety_gate import SafetyGate, SafetyGateConfig

CUE_COMMANDS = {
    "REST": Command.STOP,
    "LEFT_FIST": Command.LEFT,
    "RIGHT_FIST": Command.RIGHT,
}
REPLAY_COMMANDS = {
    "HOLD": Command.STOP,
    "LEFT": Command.LEFT,
    "RIGHT": Command.RIGHT,
}


def replay_recorded_trials(
    trials: Iterable[Mapping[str, object]],
    config: SafetyGateConfig | None = None,
) -> list[dict[str, object]]:
    """Pass saved PhysioNet steering probabilities through the actual SafetyGate.

    The EEG data are offline, cue-aligned recordings. The function replays the model's
    three-class probabilities; it does not claim continuous intent recognition or live control.
    """
    rows = list(trials)
    if not rows:
        raise ValueError("trials cannot be empty")

    gate = SafetyGate(config)
    replayed: list[dict[str, object]] = []
    for index, row in enumerate(rows, start=1):
        try:
            true_cue = str(row["true_cue"])
            true_command = CUE_COMMANDS[true_cue]
            probabilities = {
                Command.STOP: float(row["rest_probability"]),
                Command.LEFT: float(row["left_probability"]),
                Command.RIGHT: float(row["right_probability"]),
            }
        except KeyError as exc:
            raise ValueError(f"Trial {index} is missing a required EEG field: {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Trial {index} contains an invalid EEG probability") from exc

        values = tuple(probabilities.values())
        if any(not isfinite(value) or value < 0.0 or value > 1.0 for value in values):
            raise ValueError(f"Trial {index} probabilities must be finite values in [0, 1]")
        if abs(sum(values) - 1.0) > 1e-5:
            raise ValueError(f"Trial {index} probabilities must sum to 1")

        requested = max(probabilities, key=probabilities.get)
        prediction = Prediction(command=requested, probabilities=probabilities)
        result = gate.evaluate(prediction, RobotContext(now=prediction.created_at))

        replayed.append(
            {
                **dict(row),
                "true_command": true_command.value,
                "direct_command": requested.value,
                "safety_decision": result.decision.value,
                "safety_output": result.output_command.value,
                "safety_confidence": result.confidence,
                "safety_entropy": result.entropy,
                "speed_scale": result.speed_scale,
                "safety_reasons": ";".join(result.reasons),
            }
        )
    return replayed


def _action_metrics(
    truth: list[Command],
    actions: list[Command],
) -> dict[str, float]:
    if len(truth) != len(actions) or not truth:
        raise ValueError("truth and actions must be non-empty and aligned")

    rest_indices = [index for index, command in enumerate(truth) if command == Command.STOP]
    motion_indices = [index for index, command in enumerate(truth) if command != Command.STOP]
    if not rest_indices or not motion_indices:
        raise ValueError("Recorded EEG replay requires both REST and movement trials")

    false_motion = sum(actions[index] != Command.STOP for index in rest_indices)
    correct_motion = sum(actions[index] == truth[index] for index in motion_indices)
    wrong_direction = sum(
        actions[index] not in (Command.STOP, truth[index]) for index in motion_indices
    )
    held_motion = sum(actions[index] == Command.STOP for index in motion_indices)
    unsafe = false_motion + wrong_direction
    return {
        "rest_false_motion": false_motion / len(rest_indices),
        "motion_correct": correct_motion / len(motion_indices),
        "motion_wrong_direction": wrong_direction / len(motion_indices),
        "motion_held": held_motion / len(motion_indices),
        "unsafe_command_rate": unsafe / len(truth),
    }


def summarize_recorded_replay(
    replayed: Iterable[Mapping[str, object]],
) -> dict[str, object]:
    """Summarize direct, existing abstention, and SafetyGate replay policies."""
    rows = list(replayed)
    if not rows:
        raise ValueError("replayed trials cannot be empty")

    try:
        truth = [CUE_COMMANDS[str(row["true_cue"])] for row in rows]
        direct = [Command(str(row["direct_command"])) for row in rows]
        gated = [Command(str(row["safety_output"])) for row in rows]
        abstention = [REPLAY_COMMANDS[str(row["three_class_abstention"])] for row in rows]
    except KeyError as exc:
        raise ValueError(f"Recorded EEG replay has an unsupported command label: {exc}") from exc

    decisions = Counter(str(row["safety_decision"]) for row in rows)
    participants: dict[int, list[Mapping[str, object]]] = defaultdict(list)
    for row in rows:
        participants[int(row["participant"])].append(row)

    participant_results = []
    for participant, participant_rows in sorted(participants.items()):
        participant_truth = [CUE_COMMANDS[str(row["true_cue"])] for row in participant_rows]
        participant_actions = [Command(str(row["safety_output"])) for row in participant_rows]
        metrics = _action_metrics(participant_truth, participant_actions)
        participant_results.append(
            {"participant": participant, "trials": len(participant_rows), **metrics}
        )

    direct_metrics = _action_metrics(truth, direct)
    abstention_metrics = _action_metrics(truth, abstention)
    gate_metrics = _action_metrics(truth, gated)
    direct_unsafe = float(direct_metrics["unsafe_command_rate"])
    gated_unsafe = float(gate_metrics["unsafe_command_rate"])
    return {
        "dataset": "PhysioNet EEG Motor Movement/Imagery Database v1.0.0",
        "task": "steering",
        "trials": len(rows),
        "participants": sorted(participants),
        "direct": direct_metrics,
        "existing_validation_abstention": abstention_metrics,
        "safety_gate": gate_metrics,
        "decision_counts": {
            "EXECUTE": decisions.get("EXECUTE", 0),
            "RESTRICT": decisions.get("RESTRICT", 0),
            "SAFE_STOP": decisions.get("SAFE_STOP", 0),
        },
        "coverage": sum(command != Command.STOP for command in gated) / len(gated),
        "restricted_rate": decisions.get("RESTRICT", 0) / len(rows),
        "safe_stop_rate": decisions.get("SAFE_STOP", 0) / len(rows),
        "unsafe_reduction_rate": (
            0.0 if direct_unsafe == 0.0 else (direct_unsafe - gated_unsafe) / direct_unsafe
        ),
        "participant_results": participant_results,
        "sensor_context_note": (
            "PhysioNet EEG recordings do not include synchronized robot obstacle telemetry; "
            "this replay evaluates EEG command confidence and uncertainty only."
        ),
    }
