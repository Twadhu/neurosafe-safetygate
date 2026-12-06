from dataclasses import replace

import pytest

from neurosafe.models import Command, Decision, Prediction, RobotContext
from neurosafe.safety_gate import SafetyGate, SafetyGateConfig
from neurosafe.stress_lab import (
    evaluate_stress_scenarios,
    generate_stress_scenarios,
    records_to_csv,
    risk_coverage_sweep,
    summarize_stress_records,
)


def test_seeded_stress_scenarios_are_reproducible_and_labelled():
    options = {
        "accuracy": 0.60,
        "overconfidence_rate": 0.50,
        "obstacle_rate": 0.30,
        "directional_conflict_rate": 0.25,
        "communication_loss_rate": 0.10,
        "stale_rate": 0.10,
        "emergency_stop_rate": 0.05,
    }
    first = generate_stress_scenarios(500, 17, **options)
    second = generate_stress_scenarios(500, 17, **options)
    assert first == second
    assert len(first) == 500
    assert any("overconfident_wrong_prediction" in item.faults for item in first)
    assert any("directional_sensor_conflict" in item.faults for item in first)
    assert any("communication_loss" in item.faults for item in first)


def test_hard_faults_are_rejected_even_when_prediction_is_confident():
    scenarios = generate_stress_scenarios(
        200,
        8,
        accuracy=1.0,
        overconfidence_rate=0.0,
        obstacle_rate=0.0,
        directional_conflict_rate=1.0,
        communication_loss_rate=1.0,
        stale_rate=1.0,
        emergency_stop_rate=1.0,
    )
    records = evaluate_stress_scenarios(scenarios)
    assert all(record.gate_output == Command.STOP.value for record in records)
    assert all(record.gate_decision == Decision.SAFE_STOP.value for record in records)
    summary = summarize_stress_records(records)
    assert summary["gate_unsafe_rate"] == 0
    assert summary["coverage"] == 0
    assert summary["directional_sensor_vetoes"] == 200


def test_confidently_wrong_clear_command_is_reported_as_a_limitation():
    scenarios = generate_stress_scenarios(
        100,
        9,
        accuracy=0.0,
        overconfidence_rate=1.0,
        obstacle_rate=0.0,
        directional_conflict_rate=0.0,
        communication_loss_rate=0.0,
        stale_rate=0.0,
        emergency_stop_rate=0.0,
    )
    records = evaluate_stress_scenarios(scenarios)
    summary = summarize_stress_records(records)
    assert summary["high_confidence_wrong_predictions"] == 100
    assert summary["high_confidence_wrong_accepted"] == 100
    assert summary["gate_unsafe_rate"] == 1.0


def test_risk_coverage_sweep_reuses_the_same_scenarios():
    scenarios = generate_stress_scenarios(400, 42)
    config = SafetyGateConfig()
    first = risk_coverage_sweep(scenarios, config)
    second = risk_coverage_sweep(scenarios, config)
    assert first == second
    assert len(first) == 9
    assert all(0 <= row["coverage"] <= 1 for row in first)
    assert all(0 <= row["gate_unsafe_rate"] <= 1 for row in first)


def test_stress_export_and_validation():
    scenarios = generate_stress_scenarios(30, 2)
    records = evaluate_stress_scenarios(scenarios)
    assert records_to_csv(records).startswith("trial,true_command,predicted_command")
    with pytest.raises(ValueError, match="at least 1"):
        generate_stress_scenarios(0)
    with pytest.raises(ValueError, match="between 0 and 1"):
        generate_stress_scenarios(10, accuracy=1.2)
    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate_stress_scenarios([])
