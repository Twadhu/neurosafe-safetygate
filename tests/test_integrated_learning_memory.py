"""Mission-gated learning persistence using actual integrated simulation outcomes."""

from __future__ import annotations

import json

from neurosafe.embodied.controller import SKILLS
from neurosafe.embodied.plasticity import RewardModulatedPlasticity
from neurosafe.integrated_simulation import (
    IntegratedMissionResult,
    IntegratedSimulationConfig,
    run_integrated_mission,
)
from neurosafe.intent_channels import CHANNEL_NAMES
from neurosafe.learning_manager import LearningManager, LearningSnapshot
from neurosafe.spiking_brain import ChannelReliability


def snapshot_from(result: IntegratedMissionResult) -> LearningSnapshot:
    return LearningSnapshot(
        channel_gains=dict(result.final_channel_gains),
        skill_weights=dict(result.final_skill_weights),
    )


def test_real_missions_save_restore_and_roll_back_without_oscillation(tmp_path):
    config = IntegratedSimulationConfig(goal=(0.45, 0.0), max_ticks=16)
    first_mission = run_integrated_mission(6, "agreement", config=config)
    second_mission = run_integrated_mission(7, "agreement", config=config)
    assert first_mission.completed and second_mission.completed

    manager = LearningManager(tmp_path, min_samples=1)
    first_snapshot = snapshot_from(first_mission)
    first = manager.commit(first_mission.as_mission_outcome(), snapshot=first_snapshot)
    assert first.committed and first.revision == 1
    assert manager.load() == first_snapshot

    reliability = ChannelReliability(CHANNEL_NAMES)
    plasticity = RewardModulatedPlasticity(SKILLS)
    reliability.gains["eeg"] = 0.6
    plasticity.weights["advance"] = 0.8
    restored = manager.restore(reliability=reliability, plasticity=plasticity)
    assert restored.restored and restored.revision == 1
    assert reliability.gains == first_snapshot.channel_gains
    assert plasticity.weights == first_snapshot.skill_weights

    second_snapshot = snapshot_from(second_mission)
    second_snapshot.channel_gains["eeg"] = 0.8  # distinct, safe and within [0.25, 1.0]
    assert second_snapshot.channel_gains != first_snapshot.channel_gains
    second = manager.commit(second_mission.as_mission_outcome(), snapshot=second_snapshot)
    assert second.committed and second.revision == 2
    assert manager.load() == second_snapshot
    assert json.loads(manager.previous_path.read_text(encoding="utf-8"))["revision"] == 1

    reliability.gains["eeg"] = 0.5
    restored = manager.restore(reliability=reliability, plasticity=plasticity)
    assert restored.restored and restored.revision == 2
    assert reliability.gains == second_snapshot.channel_gains

    rolled_back = manager.rollback(reliability=reliability, plasticity=plasticity)
    assert rolled_back.restored and rolled_back.source == "previous"
    assert rolled_back.revision == 1
    assert reliability.gains == first_snapshot.channel_gains
    assert plasticity.weights == first_snapshot.skill_weights
    assert manager.load() == first_snapshot
    assert json.loads(manager.latest_path.read_text(encoding="utf-8"))["revision"] == 1
    assert not manager.previous_path.exists()

    # Revision 2 is not a redo target: another rollback goes cold, never back to revision 2.
    cold = manager.rollback(reliability=reliability, plasticity=plasticity)
    assert cold.cold and cold.revision is None
    assert reliability.gains == dict.fromkeys(CHANNEL_NAMES, 1.0)
    assert plasticity.weights == dict.fromkeys(SKILLS, 1.0)
    assert not manager.latest_path.exists() and not manager.previous_path.exists()


def test_blocked_mission_margin_violations_prevent_checkpoint_commit(tmp_path):
    # The goal is already reached, so rejection is specifically due to the measured margin,
    # not an incomplete mission or a lack of samples.
    config = IntegratedSimulationConfig(goal=(0.0, 0.0), max_ticks=1)
    mission = run_integrated_mission(4, "blocked", config=config)
    outcome = mission.as_mission_outcome()

    assert outcome.completed and outcome.collisions == 0
    assert outcome.margin_violations > 0
    assert outcome.rejection_reason(minimum_samples=1) == "mission had safety-margin violations"

    manager = LearningManager(tmp_path, min_samples=1)
    result = manager.commit(outcome, snapshot=snapshot_from(mission))
    assert not result.committed and "margin" in result.reason
    assert not manager.latest_path.exists() and not manager.previous_path.exists()
