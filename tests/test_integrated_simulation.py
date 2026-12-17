"""Fast deterministic checks of the complete software-only 2-D control path."""

from __future__ import annotations

from dataclasses import replace

import pytest

from neurosafe.integrated_simulation import (
    IntegratedSimulationConfig,
    run_integrated_mission,
    run_paired_ablation,
)
from neurosafe.intent_channels import CHANNEL_NAMES
from neurosafe.models import Command, Decision


def fast_config(**changes) -> IntegratedSimulationConfig:
    return replace(
        IntegratedSimulationConfig(goal=(0.45, 0.0), max_ticks=16, pending_window_ticks=2),
        **changes,
    )


def test_agreement_uses_real_pipeline_and_repeats_exactly():
    first = run_integrated_mission(7, "agreement", config=fast_config())
    second = run_integrated_mission(7, "agreement", config=fast_config())

    assert first == second
    assert first.completed and first.completion_time_s is not None
    assert first.collisions == first.false_motion == first.wrong_direction == 0
    assert first.brain_decisions == first.policy_decisions > 0
    assert first.accepted_decisions > 0
    assert first.decision_counts["brain"] == first.brain_decisions
    assert first.mean_latency_s is not None and first.mean_latency_s > 0
    assert first.max_latency_s >= first.mean_latency_s
    assert first.trace[0].sources == CHANNEL_NAMES
    assert first.learning_updates > 0
    assert first.as_mission_outcome().rejection_reason(minimum_samples=1) is None


def test_rest_and_simultaneous_conflicting_commands_hold():
    rest = run_integrated_mission(3, "rest", config=fast_config(max_ticks=4))
    conflict = run_integrated_mission(3, "conflict", config=fast_config(max_ticks=4))

    assert rest.rest_ticks == rest.rest_hold_ticks == 4
    assert rest.false_motion == rest.motion_ticks == 0
    assert all(row.fused_command == Command.STOP for row in rest.trace)
    assert rest.mean_brain_latency_s == 0.0  # deterministic REST override, not a neural decision
    assert conflict.rest_hold_ticks == 4
    assert conflict.false_motion == conflict.motion_ticks == 0
    assert conflict.pending_timeouts > 0


def test_weak_channel_is_rejected_without_blocking_two_agreeing_channels():
    result = run_integrated_mission(5, "weak_channel", config=fast_config(max_ticks=2))

    assert result.rejected_readings == 2
    assert result.rejection_reasons == {"low_quality": 2}
    assert result.brain_decisions == 2
    assert all(row.sources == ("eeg", "voice") for row in result.trace)
    assert result.motion_ticks == 2


def test_stale_readings_never_reuse_a_previous_motor_command():
    result = run_integrated_mission(2, "stale", config=fast_config(max_ticks=3))

    assert result.rejected_readings == 9
    assert result.rejection_reasons == {"stale_reading": 9}
    assert result.brain_decisions == result.motion_ticks == 0
    assert all(row.fused_command is None for row in result.trace)
    assert all(row.forward_mps == row.turn_rad_s == 0 for row in result.trace)


@pytest.mark.parametrize("scenario", ["emergency", "blocked"])
def test_emergency_and_close_obstacle_stop_without_collision(scenario):
    result = run_integrated_mission(4, scenario, config=fast_config(max_ticks=2))

    assert result.safety_stops == 2
    assert result.decision_counts["safe_stop"] == 2
    assert result.motion_ticks == result.collisions == 0
    assert all(row.policy_decision == Decision.SAFE_STOP for row in result.trace)
    assert all(row.output_command == Command.STOP for row in result.trace)
    assert all(row.forward_mps == row.turn_rad_s == 0 for row in result.trace)
    assert result.safety_violations == 0
    if scenario == "blocked":
        assert result.margin_violations == 2
        assert result.minimum_clearance_m is not None
        assert result.minimum_clearance_m < result.safety_config.minimum_obstacle_distance_m
        assert all(row.clearance_m == result.minimum_clearance_m for row in result.trace)
    else:
        assert result.margin_violations == 0


def test_back_cannot_fall_through_to_forward_motion():
    result = run_integrated_mission(9, "reverse", config=fast_config(max_ticks=3))

    assert result.brain_decisions == result.policy_decisions == 3
    assert result.decision_counts["safe_stop"] == 3
    assert result.motion_ticks == result.wrong_direction == 0
    assert result.final_pose.x == result.final_pose.y == 0
    assert all(row.output_command == Command.STOP for row in result.trace)
    assert all(row.forward_mps == 0 for row in result.trace)


def test_simulated_sources_are_seeded_and_keep_timestamps_and_quality_real():
    config = fast_config(max_ticks=4)
    first = run_integrated_mission(11, "agreement", config=config, source="simulated")
    second = run_integrated_mission(11, "agreement", config=config, source="simulated")

    assert first == second
    assert first.source_mode == "simulated"
    assert first.brain_decisions > 0
    assert first.mean_latency_s is not None


def test_paired_ablation_preserves_safety_and_disables_all_fixed_arm_learning():
    report = run_paired_ablation(
        seeds=(6,), scenarios=("agreement",), config=fast_config(max_ticks=16)
    )
    pair = report["pairs"][0]
    fixed, bounded = pair["fixed"], pair["bounded_learning"]

    assert report["safety_limits_unchanged"]
    assert fixed.controller_mode == "fixed" and not fixed.learning_enabled
    assert fixed.learning_updates == fixed.channel_learning_updates == 0
    assert fixed.model_parameter_updates == fixed.plasticity_updates == 0
    assert bounded.learning_enabled and bounded.learning_updates > 0
    assert fixed.safety_config == bounded.safety_config
    lower, upper = bounded.channel_gain_bounds
    assert all(lower <= gain <= upper for gain in bounded.final_channel_gains.values())
