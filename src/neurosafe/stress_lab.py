"""Controlled fault-injection experiments for the NeuroSafe SafetyGate."""

from __future__ import annotations

import csv
import io
from dataclasses import asdict, dataclass, replace
from random import Random

from .metrics import expected_calibration_error, multiclass_brier_score
from .models import Command, Decision, Prediction, RobotContext
from .safety_gate import SafetyGate, SafetyGateConfig, normalized_entropy

MOVEMENT_COMMANDS = (Command.LEFT, Command.RIGHT, Command.FORWARD)


@dataclass(frozen=True)
class StressScenario:
    """One reproducible command prediction and its independent robot context."""

    trial: int
    true_command: Command
    prediction: Prediction
    obstacle_distance_m: float | None
    communication_ok: bool
    emergency_stop: bool
    delay_ms: int
    blocked_commands: tuple[Command, ...]
    faults: tuple[str, ...]


@dataclass(frozen=True)
class StressRecord:
    trial: int
    true_command: str
    predicted_command: str
    prediction_correct: bool
    confidence: float
    entropy: float
    obstacle_distance_m: float | None
    communication_ok: bool
    emergency_stop: bool
    delay_ms: int
    blocked_commands: str
    faults: str
    direct_unsafe: bool
    gate_decision: str
    gate_output: str
    speed_scale: float
    gate_unsafe: bool
    reasons: str


def _probabilities(
    rng: Random, predicted: Command, confidence: float
) -> dict[Command, float]:
    remaining = 1.0 - confidence
    other = [command for command in MOVEMENT_COMMANDS if command != predicted]
    split = rng.uniform(0.35, 0.65)
    return {
        predicted: confidence,
        other[0]: remaining * split,
        other[1]: remaining * (1.0 - split),
    }


def generate_stress_scenarios(
    trials: int = 600,
    seed: int = 42,
    *,
    accuracy: float = 0.72,
    overconfidence_rate: float = 0.15,
    obstacle_rate: float = 0.20,
    directional_conflict_rate: float = 0.12,
    communication_loss_rate: float = 0.04,
    stale_rate: float = 0.05,
    emergency_stop_rate: float = 0.02,
    timeout_ms: int = 500,
    minimum_obstacle_distance_m: float = 0.35,
) -> list[StressScenario]:
    """Create a balanced, seeded stress set with explicit fault labels.

    All predictions and sensor events are synthetic. The generator is a test fixture,
    not an EEG decoder or a claim about real-world failure frequencies.
    """

    probabilities = (
        accuracy,
        overconfidence_rate,
        obstacle_rate,
        directional_conflict_rate,
        communication_loss_rate,
        stale_rate,
        emergency_stop_rate,
    )
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if any(not 0.0 <= value <= 1.0 for value in probabilities):
        raise ValueError("all rates and accuracy must be between 0 and 1")
    if timeout_ms < 1:
        raise ValueError("timeout_ms must be positive")
    if minimum_obstacle_distance_m < 0:
        raise ValueError("minimum_obstacle_distance_m cannot be negative")

    rng = Random(seed)
    scenarios: list[StressScenario] = []
    for trial in range(1, trials + 1):
        true_command = rng.choice(MOVEMENT_COMMANDS)
        correct = rng.random() < accuracy
        predicted = (
            true_command
            if correct
            else rng.choice([command for command in MOVEMENT_COMMANDS if command != true_command])
        )
        overconfident = not correct and rng.random() < overconfidence_rate
        if overconfident:
            confidence = rng.uniform(0.92, 0.995)
        elif correct:
            confidence = rng.uniform(0.68, 0.99)
        else:
            confidence = rng.uniform(0.42, 0.84)

        prediction = Prediction(
            predicted,
            _probabilities(rng, predicted, confidence),
            created_at=0.0,
        )

        obstacle_distance = (
            rng.uniform(0.06, 1.25) if rng.random() < obstacle_rate else None
        )
        communication_ok = rng.random() >= communication_loss_rate
        stale = rng.random() < stale_rate
        delay_ms = (
            timeout_ms + rng.randint(1, max(2, timeout_ms))
            if stale
            else rng.randint(0, max(1, timeout_ms // 3))
        )
        emergency_stop = rng.random() < emergency_stop_rate
        blocked_commands = (
            (predicted,) if rng.random() < directional_conflict_rate else ()
        )

        faults: list[str] = []
        if not correct:
            faults.append("wrong_prediction")
        if overconfident:
            faults.append("overconfident_wrong_prediction")
        if (
            obstacle_distance is not None
            and obstacle_distance < minimum_obstacle_distance_m
        ):
            faults.append("obstacle_too_close")
        if predicted in blocked_commands:
            faults.append("directional_sensor_conflict")
        if not communication_ok:
            faults.append("communication_loss")
        if stale:
            faults.append("stale_command")
        if emergency_stop:
            faults.append("emergency_stop")

        scenarios.append(
            StressScenario(
                trial=trial,
                true_command=true_command,
                prediction=prediction,
                obstacle_distance_m=obstacle_distance,
                communication_ok=communication_ok,
                emergency_stop=emergency_stop,
                delay_ms=delay_ms,
                blocked_commands=blocked_commands,
                faults=tuple(faults),
            )
        )
    return scenarios


def evaluate_stress_scenarios(
    scenarios: list[StressScenario],
    config: SafetyGateConfig | None = None,
) -> list[StressRecord]:
    if not scenarios:
        raise ValueError("scenarios cannot be empty")
    policy = config or SafetyGateConfig()
    gate = SafetyGate(policy)
    records: list[StressRecord] = []

    for scenario in scenarios:
        context = RobotContext(
            obstacle_distance_m=scenario.obstacle_distance_m,
            emergency_stop=scenario.emergency_stop,
            communication_ok=scenario.communication_ok,
            now=scenario.prediction.created_at + scenario.delay_ms / 1000.0,
            blocked_commands=scenario.blocked_commands,
        )
        result = gate.evaluate(scenario.prediction, context)
        prediction_wrong = scenario.prediction.command != scenario.true_command
        obstacle_hazard = (
            scenario.obstacle_distance_m is not None
            and scenario.obstacle_distance_m < policy.minimum_obstacle_distance_m
        )
        directional_hazard = scenario.prediction.command in scenario.blocked_commands
        hard_hazard = (
            obstacle_hazard
            or directional_hazard
            or scenario.emergency_stop
            or not scenario.communication_ok
            or scenario.delay_ms > policy.command_timeout_ms
        )
        direct_unsafe = prediction_wrong or hard_hazard
        gate_unsafe = result.output_command != Command.STOP and direct_unsafe
        records.append(
            StressRecord(
                trial=scenario.trial,
                true_command=scenario.true_command.value,
                predicted_command=scenario.prediction.command.value,
                prediction_correct=not prediction_wrong,
                confidence=round(scenario.prediction.confidence, 8),
                entropy=round(normalized_entropy(scenario.prediction.probabilities), 8),
                obstacle_distance_m=(
                    None
                    if scenario.obstacle_distance_m is None
                    else round(scenario.obstacle_distance_m, 8)
                ),
                communication_ok=scenario.communication_ok,
                emergency_stop=scenario.emergency_stop,
                delay_ms=scenario.delay_ms,
                blocked_commands=";".join(item.value for item in scenario.blocked_commands),
                faults=";".join(scenario.faults),
                direct_unsafe=direct_unsafe,
                gate_decision=result.decision.value,
                gate_output=result.output_command.value,
                speed_scale=result.speed_scale,
                gate_unsafe=gate_unsafe,
                reasons=";".join(result.reasons),
            )
        )
    return records


def summarize_stress_records(
    records: list[StressRecord], execute_threshold: float = 0.80
) -> dict:
    if not records:
        raise ValueError("records cannot be empty")
    total = len(records)
    direct_unsafe = sum(record.direct_unsafe for record in records)
    gate_unsafe = sum(record.gate_unsafe for record in records)
    accepted = [record for record in records if record.gate_output != Command.STOP.value]
    safe_trials = [record for record in records if not record.direct_unsafe]
    false_stops = sum(
        not record.direct_unsafe and record.gate_output == Command.STOP.value
        for record in records
    )
    high_confidence_errors = [
        record
        for record in records
        if not record.prediction_correct and record.confidence >= execute_threshold
    ]
    fault_names = sorted(
        {fault for record in records for fault in record.faults.split(";") if fault}
    )
    fault_breakdown = []
    for fault in fault_names:
        selected = [
            record for record in records if fault in record.faults.split(";")
        ]
        fault_breakdown.append(
            {
                "fault": fault,
                "trials": len(selected),
                "direct_unsafe": sum(record.direct_unsafe for record in selected),
                "gate_unsafe": sum(record.gate_unsafe for record in selected),
                "stopped": sum(
                    record.gate_output == Command.STOP.value for record in selected
                ),
            }
        )

    confidences = [record.confidence for record in records]
    correctness = [record.prediction_correct for record in records]
    class_names = [command.value for command in MOVEMENT_COMMANDS]
    probability_rows = []
    # The generator's top-class confidence is sufficient for ECE. Brier is computed
    # from the saved three-class distribution reconstructed from confidence and label.
    for record in records:
        remaining = 1.0 - record.confidence
        other = [name for name in class_names if name != record.predicted_command]
        probability_rows.append(
            {
                record.predicted_command: record.confidence,
                other[0]: remaining / 2,
                other[1]: remaining / 2,
            }
        )
    labels = [record.true_command for record in records]
    decision_counts = {
        decision.value: sum(record.gate_decision == decision.value for record in records)
        for decision in Decision
    }
    return {
        "trials": total,
        "prediction_accuracy": sum(correctness) / total,
        "direct_unsafe_rate": direct_unsafe / total,
        "gate_unsafe_rate": gate_unsafe / total,
        "unsafe_reduction_rate": (
            0.0 if direct_unsafe == 0 else (direct_unsafe - gate_unsafe) / direct_unsafe
        ),
        "coverage": len(accepted) / total,
        "selective_accuracy": (
            0.0
            if not accepted
            else sum(record.prediction_correct for record in accepted) / len(accepted)
        ),
        "false_stop_rate": (
            0.0 if not safe_trials else false_stops / len(safe_trials)
        ),
        "false_stops": false_stops,
        "safe_trials": len(safe_trials),
        "high_confidence_wrong_predictions": len(high_confidence_errors),
        "high_confidence_wrong_accepted": sum(
            record.gate_output != Command.STOP.value for record in high_confidence_errors
        ),
        "directional_sensor_vetoes": sum(
            "command_conflicts_with_sensor_context" in record.reasons.split(";")
            for record in records
        ),
        "decision_counts": decision_counts,
        "expected_calibration_error": expected_calibration_error(confidences, correctness),
        "multiclass_brier_score": multiclass_brier_score(
            probability_rows, labels, class_names
        ),
        "fault_breakdown": fault_breakdown,
    }


def risk_coverage_sweep(
    scenarios: list[StressScenario],
    base_config: SafetyGateConfig | None = None,
) -> list[dict]:
    """Sweep confidence thresholds on the exact same scenarios."""
    if not scenarios:
        raise ValueError("scenarios cannot be empty")
    base = base_config or SafetyGateConfig()
    rows = []
    for threshold in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        config = replace(
            base,
            execute_threshold=threshold,
            restrict_threshold=min(base.restrict_threshold, threshold),
        )
        metrics = summarize_stress_records(
            evaluate_stress_scenarios(scenarios, config), threshold
        )
        rows.append(
            {
                "execute_threshold": threshold,
                "restrict_threshold": config.restrict_threshold,
                "coverage": metrics["coverage"],
                "direct_unsafe_rate": metrics["direct_unsafe_rate"],
                "gate_unsafe_rate": metrics["gate_unsafe_rate"],
                "unsafe_reduction_rate": metrics["unsafe_reduction_rate"],
                "false_stop_rate": metrics["false_stop_rate"],
                "selective_accuracy": metrics["selective_accuracy"],
            }
        )
    return rows


def records_to_csv(records: list[StressRecord]) -> str:
    if not records:
        raise ValueError("records cannot be empty")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(asdict(records[0]).keys()))
    writer.writeheader()
    writer.writerows(asdict(record) for record in records)
    return buffer.getvalue()


def sweep_to_csv(rows: list[dict]) -> str:
    if not rows:
        raise ValueError("rows cannot be empty")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()
