import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from neurosafe.embodied.context import ContextLibrary, ContextRecord
from neurosafe.embodied.controller import BodyModel
from neurosafe.embodied.plasticity import RewardModulatedPlasticity
from neurosafe.learning_manager import (
    MAX_FILE_BYTES,
    SCHEMA,
    VERSION,
    LearningCheckpointError,
    LearningManager,
    LearningSnapshot,
    MissionOutcome,
)
from neurosafe.safety_gate import SafetyGateConfig
from neurosafe.spiking_brain import ChannelReliability


def outcome(**changes):
    values = {
        "completed": True,
        "collisions": 0,
        "margin_violations": 0,
        "safety_violations": 0,
        "samples": 20,
    }
    values.update(changes)
    return MissionOutcome(**values)


def learners():
    reliability = ChannelReliability(("eeg", "voice"))
    plasticity = RewardModulatedPlasticity(("advance", "wait"))
    return reliability, plasticity


def reseal(document):
    body = {
        key: document[key]
        for key in ("schema", "version", "revision", "snapshot")
    }
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"))
    document["sha256"] = hashlib.sha256(encoded.encode()).hexdigest()


def test_capture_and_restore_only_detached_bounded_learning_state():
    manager = LearningManager("/unused", min_context_ticks=5)
    reliability, plasticity = learners()
    reliability.gains.update(eeg=0.72, voice=0.91)
    reliability.updates = 12
    plasticity.weights["advance"] = 1.12
    plasticity.eligibility["advance"] = 0.8
    plasticity.last_reward = 1.0
    plasticity.update_count = 4
    body = {"base": BodyModel(), "marked": BodyModel()}
    body["base"].forward, body["base"].turn = 0.65, 0.8
    body["marked"].forward, body["marked"].turn = 1.1, 0.9
    library = ContextLibrary()
    library.contexts = [
        ContextRecord("ctx0", 1.0, 1.0, 20, 4),
        ContextRecord("ctx1", 0.7, 0.8, 8, 2),
        ContextRecord("ctx2", 0.9, 0.9, 1, 1),
    ]

    snapshot = manager.capture(
        reliability=reliability,
        plasticity=plasticity,
        body_models=body,
        context_library=library,
    )
    assert snapshot.as_dict() == {
        "channel_gains": {"eeg": 0.72, "voice": 0.91},
        "skill_weights": {"advance": 1.12, "wait": 1.0},
        "body_gains": {
            "base": {"forward": 0.65, "turn": 0.8},
            "marked": {"forward": 1.1, "turn": 0.9},
        },
        "contexts": [
            {"name": "ctx0", "forward": 1.0, "turn": 1.0, "visits": 4},
            {"name": "ctx1", "forward": 0.7, "turn": 0.8, "visits": 2},
        ],
    }

    # Capture is detached and restore clears transient credit rather than carrying it across missions.
    reliability.gains["eeg"] = 0.4
    plasticity.weights["advance"] = 0.8
    gate = SafetyGateConfig()
    original_gate = asdict(gate)
    manager.restore_snapshot(
        snapshot,
        reliability=reliability,
        plasticity=plasticity,
        body_models=body,
        context_library=library,
    )
    assert snapshot.channel_gains["eeg"] == 0.72
    assert reliability.gains == {"eeg": 0.72, "voice": 0.91}
    assert reliability.updates == 0
    assert plasticity.weights == {"advance": 1.12, "wait": 1.0}
    assert not any(plasticity.eligibility.values())
    assert plasticity.last_time is None and plasticity.last_reward is None
    assert plasticity.update_count == 0
    assert (body["base"].forward, body["base"].turn) == (0.65, 0.8)
    assert [row.name for row in library.contexts] == ["ctx0", "ctx1"]
    assert all(row.ticks == 0 for row in library.contexts)
    assert asdict(gate) == original_gate


def test_restore_is_runtime_compatible_and_never_imports_runtime_bounds():
    manager = LearningManager("/unused")
    reliability, plasticity = learners()
    with pytest.raises(LearningCheckpointError, match="channel set"):
        manager.restore_snapshot(
            LearningSnapshot(channel_gains={"other": 1.0}), reliability=reliability
        )
    assert reliability.gains == {"eeg": 1.0, "voice": 1.0}

    with pytest.raises(LearningCheckpointError, match="runtime's bounds"):
        manager.restore_snapshot(
            LearningSnapshot(channel_gains={"eeg": 0.1, "voice": 1.0}),
            reliability=reliability,
        )
    original = (
        plasticity.learning_rate,
        plasticity.trace_time_constant_s,
        plasticity.minimum_weight,
        plasticity.maximum_weight,
    )
    with pytest.raises(LearningCheckpointError, match="motor-skill set"):
        manager.restore_snapshot(
            LearningSnapshot(skill_weights={"advance": 1.1}), plasticity=plasticity
        )
    assert original == (
        plasticity.learning_rate,
        plasticity.trace_time_constant_s,
        plasticity.minimum_weight,
        plasticity.maximum_weight,
    )


@pytest.mark.parametrize(
    "bad",
    [
        outcome(completed=False),
        outcome(collisions=1),
        outcome(margin_violations=1),
        outcome(safety_violations=1),
        outcome(samples=4),
        outcome(completed=1),
        outcome(collisions=-1),
        outcome(samples=True),
    ],
)
def test_commit_rejects_unsafe_or_underevidenced_missions_without_files(tmp_path, bad):
    manager = LearningManager(tmp_path, min_samples=5)
    reliability, plasticity = learners()
    reliability.gains["eeg"] = 0.6
    result = manager.commit(bad, reliability=reliability, plasticity=plasticity)
    assert not result.committed and not result.accepted
    assert result.reason.startswith("rejected")
    assert not manager.latest_path.exists() and not manager.previous_path.exists()


def test_successful_commits_rotate_versions_and_rollback_is_one_way(tmp_path):
    manager = LearningManager(tmp_path, min_samples=5)
    reliability, plasticity = learners()
    reliability.gains["eeg"] = 0.8
    plasticity.weights["advance"] = 1.1
    first = manager.commit(outcome(), reliability=reliability, plasticity=plasticity)
    assert first.committed and first.revision == 1
    assert manager.latest_path.exists() and not manager.previous_path.exists()

    reliability.gains["eeg"] = 0.6
    plasticity.weights["advance"] = 1.2
    second = manager.commit(outcome(), reliability=reliability, plasticity=plasticity)
    assert second.committed and second.revision == 2
    latest = json.loads(manager.latest_path.read_text())
    previous = json.loads(manager.previous_path.read_text())
    assert (latest["schema"], latest["version"], latest["revision"]) == (SCHEMA, VERSION, 2)
    assert previous["revision"] == 1
    assert latest["snapshot"]["channel_gains"]["eeg"] == 0.6
    assert previous["snapshot"]["channel_gains"]["eeg"] == 0.8
    assert set(latest["snapshot"]) == {
        "channel_gains", "skill_weights", "body_gains", "contexts"
    }
    assert "raw_eeg" not in manager.latest_path.read_text()
    assert "raw_audio" not in manager.latest_path.read_text()
    assert not list(tmp_path.glob("*.tmp"))

    reliability.gains.update(eeg=1.0, voice=1.0)
    plasticity.weights["advance"] = 1.0
    restored = manager.restore(reliability=reliability, plasticity=plasticity)
    assert restored.restored and restored.source == "latest" and restored.revision == 2
    assert reliability.gains["eeg"] == 0.6

    rolled_back = manager.rollback(reliability=reliability, plasticity=plasticity)
    assert rolled_back.restored and rolled_back.source == "previous"
    assert rolled_back.revision == 1
    assert reliability.gains["eeg"] == 0.8
    assert plasticity.weights["advance"] == 1.1
    assert json.loads(manager.latest_path.read_text())["revision"] == 1
    assert not manager.previous_path.exists()

    # The rejected revision 2 is not retained as a redo target. With no older accepted state,
    # another rollback is a nominal cold start and invalidates learned files.
    cold = manager.rollback(reliability=reliability, plasticity=plasticity)
    assert cold.cold and cold.source == "cold"
    assert reliability.gains == {"eeg": 1.0, "voice": 1.0}
    assert plasticity.weights == {"advance": 1.0, "wait": 1.0}
    assert not manager.latest_path.exists() and not manager.previous_path.exists()


@pytest.mark.parametrize("failure", ["unlink", "replace"])
def test_rollback_io_failure_still_resets_live_learning_to_nominal(
    tmp_path, monkeypatch, failure
):
    manager = LearningManager(tmp_path, min_samples=5)
    reliability, plasticity = learners()
    reliability.gains["eeg"] = 0.8
    plasticity.weights["advance"] = 1.1
    assert manager.commit(outcome(), reliability=reliability, plasticity=plasticity).committed
    reliability.gains["eeg"] = 0.6
    plasticity.weights["advance"] = 1.2
    assert manager.commit(outcome(), reliability=reliability, plasticity=plasticity).committed

    if failure == "unlink":
        original = Path.unlink

        def fail_previous(path, *args, **kwargs):
            if path == manager.previous_path:
                raise OSError("injected unlink failure")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", fail_previous)
    else:
        def fail_replace(*_args):
            raise OSError("injected replace failure")

        monkeypatch.setattr("neurosafe.learning_manager.os.replace", fail_replace)

    if failure == "unlink":
        with pytest.raises(LearningCheckpointError, match="rollback failed closed"):
            manager.rollback(reliability=reliability, plasticity=plasticity)
    else:
        rejected = manager.rollback(reliability=reliability, plasticity=plasticity)
        assert rejected.cold and "rollback rejected" in rejected.status
    assert reliability.gains == {"eeg": 1.0, "voice": 1.0}
    assert plasticity.weights == {"advance": 1.0, "wait": 1.0}
    assert plasticity.update_count == 0


def test_empty_snapshot_and_mixed_capture_arguments_are_rejected(tmp_path):
    manager = LearningManager(tmp_path, min_samples=1)
    reliability, _ = learners()
    result = manager.commit(outcome(samples=1), snapshot=LearningSnapshot())
    assert not result.committed and "no learned state" in result.reason
    result = manager.commit(
        outcome(samples=1),
        snapshot=LearningSnapshot(channel_gains={"eeg": 1.0}),
        reliability=reliability,
    )
    assert not result.committed and "not both" in result.reason


@pytest.mark.parametrize(
    "change",
    [
        lambda document: document.update(schema="other"),
        lambda document: document.update(version=2),
        lambda document: document.update(revision=0),
        lambda document: document.update(sha256="0" * 64),
        lambda document: document["snapshot"]["channel_gains"].update(eeg=0.5),
        lambda document: document.update(raw_audio=[1, 2, 3]),
    ],
)
def test_tampered_latest_checkpoint_cold_starts_instead_of_restoring(tmp_path, change):
    manager = LearningManager(tmp_path, min_samples=1)
    reliability, plasticity = learners()
    reliability.gains["eeg"] = 0.75
    plasticity.weights["advance"] = 1.1
    assert manager.commit(outcome(samples=1), reliability=reliability, plasticity=plasticity).committed
    document = json.loads(manager.latest_path.read_text())
    change(document)
    manager.latest_path.write_text(json.dumps(document))

    reliability.gains.update(eeg=0.4, voice=0.4)
    plasticity.weights["advance"] = 0.8
    with pytest.raises(LearningCheckpointError):
        manager.load()
    restored = manager.restore(reliability=reliability, plasticity=plasticity)
    assert restored.cold and "rejected" in restored.status
    assert reliability.gains == {"eeg": 1.0, "voice": 1.0}
    assert plasticity.weights == {"advance": 1.0, "wait": 1.0}


@pytest.mark.parametrize("forbidden_field", ["raw_eeg", "raw_audio", "thresholds", "emergency_limits"])
def test_valid_checksum_cannot_smuggle_extra_snapshot_fields(tmp_path, forbidden_field):
    manager = LearningManager(tmp_path, min_samples=1)
    reliability, _ = learners()
    assert manager.commit(outcome(samples=1), reliability=reliability).committed
    document = json.loads(manager.latest_path.read_text())
    document["snapshot"][forbidden_field] = [0.1, 0.2]
    reseal(document)  # Also enforce the allow-list when an attacker recomputes the checksum.
    manager.latest_path.write_text(json.dumps(document))
    reliability.gains["eeg"] = 0.4
    restored = manager.restore(reliability=reliability)
    assert restored.cold and reliability.gains == {"eeg": 1.0, "voice": 1.0}


def test_bad_values_non_json_and_oversized_files_are_cold_start(tmp_path):
    manager = LearningManager(tmp_path, min_samples=1)
    reliability, _ = learners()
    assert manager.commit(outcome(samples=1), reliability=reliability).committed
    document = json.loads(manager.latest_path.read_text())
    document["snapshot"]["channel_gains"]["eeg"] = float("nan")
    reseal(document)
    manager.latest_path.write_text(json.dumps(document))
    reliability.gains["eeg"] = 0.4
    assert manager.restore(reliability=reliability).cold
    assert reliability.gains["eeg"] == 1.0

    for content in (b"not json", b"\xff\xfe\x00", b"[" + b" " * MAX_FILE_BYTES + b"]"):
        manager.latest_path.write_bytes(content)
        reliability.gains["eeg"] = 0.4
        assert manager.restore(reliability=reliability).cold
        assert reliability.gains["eeg"] == 1.0
    assert manager.restore(reliability=reliability).cold


def test_invalid_previous_or_missing_previous_rolls_back_to_full_cold_start(tmp_path):
    manager = LearningManager(tmp_path, min_samples=1)
    reliability, plasticity = learners()
    body = {"base": BodyModel()}
    library = ContextLibrary()
    assert manager.commit(
        outcome(samples=1),
        reliability=reliability,
        plasticity=plasticity,
        body_models=body,
        context_library=library,
    ).committed
    assert manager.commit(
        outcome(samples=1), snapshot=LearningSnapshot(channel_gains={"eeg": 0.7, "voice": 1.0})
    ).committed
    manager.previous_path.write_text("{}")
    reliability.gains["eeg"] = 0.4
    plasticity.weights["advance"] = 0.8
    body["base"].forward = 0.6
    library.contexts = [ContextRecord("ctx4", 0.6, 0.6)]

    result = manager.rollback(
        reliability=reliability,
        plasticity=plasticity,
        body_models=body,
        context_library=library,
    )
    assert result.cold
    assert reliability.gains == {"eeg": 1.0, "voice": 1.0}
    assert plasticity.weights == {"advance": 1.0, "wait": 1.0}
    assert (body["base"].forward, body["base"].turn) == (1.0, 1.0)
    assert [(row.name, row.forward, row.turn) for row in library.contexts] == [
        ("ctx0", 1.0, 1.0)
    ]
    assert not manager.latest_path.exists() and not manager.previous_path.exists()


def test_commit_enforces_size_before_replacing_accepted_file(tmp_path):
    manager = LearningManager(tmp_path, min_samples=1, max_file_bytes=100)
    reliability, _ = learners()
    result = manager.commit(outcome(samples=1), reliability=reliability)
    assert not result.committed and "size limit" in result.reason
    assert not manager.latest_path.exists()

    with pytest.raises(ValueError, match="max_file_bytes"):
        LearningManager(tmp_path, max_file_bytes=MAX_FILE_BYTES + 1)
    with pytest.raises(ValueError, match="min_samples"):
        LearningManager(tmp_path, min_samples=0)


def test_atomic_failure_preserves_the_last_accepted_file_and_cleans_temp(tmp_path, monkeypatch):
    manager = LearningManager(tmp_path, min_samples=1)
    reliability, _ = learners()
    reliability.gains["eeg"] = 0.8
    assert manager.commit(outcome(samples=1), reliability=reliability).committed
    original = manager.latest_path.read_bytes()

    def fail_replace(source, target):
        raise OSError("simulated write failure")

    monkeypatch.setattr("neurosafe.learning_manager.os.replace", fail_replace)
    reliability.gains["eeg"] = 0.6
    result = manager.commit(outcome(samples=1), reliability=reliability)
    assert not result.committed and "write failed" in result.reason
    assert manager.latest_path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
    assert manager.load().channel_gains["eeg"] == 0.8


def test_snapshot_constructor_and_context_evidence_filter_are_executable():
    snapshot = LearningSnapshot(channel_gains={"eeg": 0.8})
    assert snapshot.channel_gains == {"eeg": 0.8} and not snapshot.empty
    manager = LearningManager("/unused", min_context_ticks=3)
    library = ContextLibrary()
    library.contexts = [
        ContextRecord("ctx0", 1.0, 1.0, ticks=0),
        ContextRecord("ctx1", 0.8, 0.9, ticks=2),
        ContextRecord("ctx2", 0.7, 0.8, ticks=3),
    ]
    captured = manager.capture(context_library=library)
    assert [row["name"] for row in captured.contexts] == ["ctx0", "ctx2"]


def test_ros_low_gain_body_context_uses_body_model_bounds():
    manager = LearningManager("/unused")
    body = {"base": BodyModel(), "low_gain": BodyModel()}
    body["low_gain"].forward, body["low_gain"].turn = 0.55, 0.70
    snapshot = manager.capture(body_models=body)
    body["low_gain"].forward, body["low_gain"].turn = 1.0, 1.0
    manager.restore_snapshot(snapshot, body_models=body)
    assert (body["low_gain"].forward, body["low_gain"].turn) == (0.55, 0.70)

    for invalid in (0.39, 1.36):
        with pytest.raises(LearningCheckpointError, match="body gain"):
            LearningSnapshot(
                body_gains={"low_gain": {"forward": invalid, "turn": 1.0}}
            )
