import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from neurosafe import eeg_commands as ec


@pytest.fixture
def example():
    groups = np.repeat(np.arange(1, 7), 6)
    y = np.tile([0, 1, 2, 0, 1, 2], 6)
    x = np.eye(3)[y]
    origins = [(4, step * 600 + 160) for step in range(len(y))]
    return x, y, groups, origins


def test_task_codes_are_interpreted_separately():
    steering, longitudinal = ec.TASKS.values()
    assert set(steering.runs).isdisjoint(longitudinal.runs)
    assert steering.cues == ("REST", "LEFT_FIST", "RIGHT_FIST")
    assert longitudinal.cues == ("REST", "BOTH_FISTS", "BOTH_FEET")
    assert steering.replay == ("HOLD", "LEFT", "RIGHT")
    assert longitudinal.replay == ("HOLD", "FORWARD", "REVERSE")


def test_epoch_is_inside_cue_and_same_length_for_each_class():
    windows = ec.valid_windows(
        [(0, 4.2, "T0"), (4.2, 4.1, "T1"), (8.3, 4.1, "T2"), (12.5, 2, "T0")],
        160,
        14 * 160,
    )
    assert list(windows) == [(160, 560, 0), (832, 1232, 1), (1488, 1888, 2)]
    assert not list(ec.valid_windows([(0, 10, "T0"), (2, 2, "T1")], 10, 60))


def test_multiscale_loader_extracts_temporal_motor_cortex_features(monkeypatch, tmp_path):
    mne = pytest.importorskip("mne")
    pytest.importorskip("scipy")
    from mne.datasets import eegbci

    channels = [
        "FC3", "FC4", "C3", "C4", "Cz", "CP3", "CP4",
        "FC1", "FC2", "CP1", "CP2", "FCz", "CPz",
    ]
    rng = np.random.default_rng(31)
    raw = mne.io.RawArray(
        rng.normal(0, 1e-6, (len(channels), 13 * 160)),
        mne.create_info(channels, sfreq=160, ch_types=["eeg"] * len(channels)),
        verbose="ERROR",
    )
    raw.set_annotations(
        mne.Annotations(
            onset=[0.0, 4.0, 8.0],
            duration=[4.0, 4.0, 4.0],
            description=["T0", "T1", "T2"],
        )
    )
    monkeypatch.setattr(
        eegbci,
        "load_data",
        lambda subject, runs, **kwargs: [tmp_path / f"run-{run}.edf" for run in runs],
    )
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *args, **kwargs: raw.copy())

    features, labels, groups, origins = ec.load_multiscale_command_features(
        [1], ec.TASKS["steering"], tmp_path
    )

    assert features.shape == (9, 96)
    assert labels.tolist() == [0, 1, 2] * 3
    assert np.all(groups == 1)
    assert np.isfinite(features).all()
    assert len(origins) == 9
    assert {key: origins[0][key] for key in ("participant", "run", "start_sample")} == {
        "participant": 1, "run": 4, "start_sample": 160
    }
    assert origins[0]["signal_quality_ok"] is True


def test_participant_roles_and_outer_coverage(example):
    groups = example[2]
    seen = []
    for fit, validation, test in ec.participant_folds(groups):
        fit_ids, validation_ids, test_ids = (set(groups[mask]) for mask in (fit, validation, test))
        assert len(fit_ids) == 3 and len(validation_ids) == 2 and len(test_ids) == 1
        assert not (fit_ids & validation_ids or test_ids & validation_ids or fit_ids & test_ids)
        assert np.all(fit.astype(int) + validation.astype(int) + test.astype(int) == 1)
        seen.extend(test_ids)
    assert seen == list(range(1, 7))
    assert len(list(ec.participant_folds(np.arange(4)))) == 4
    with pytest.raises(ValueError, match="four participants"):
        list(ec.participant_folds(np.arange(3)))


def test_threshold_keeps_confident_motion_and_can_abstain_on_all():
    scores = np.array([[0.29, 0.60, 0.11], [0.05, 0.90, 0.05], [0.10, 0.15, 0.75]])
    y = np.array([0, 1, 2])
    threshold = ec.select_threshold(y, scores, np.ones(3), 0.10)
    assert 0.60 < threshold <= 0.75
    assert ec.gated_actions(scores, threshold).tolist() == [0, 1, 2]
    tied = np.tile([0.1, 0.8, 0.1], (3, 1))
    threshold = ec.select_threshold(y, tied, np.ones(3), 0.10)
    assert ec.gated_actions(tied, threshold).tolist() == [0, 0, 0]


def test_motion_and_rest_use_distinct_denominators():
    expected = np.array([0, 0, 1, 1, 2, 2])
    supplied = np.array([0, 1, 2, 0, 2, 2])
    assert ec.action_metrics(expected, supplied) == {
        "rest_false_motion": 0.5,
        "motion_correct": 0.5,
        "motion_wrong_direction": 0.25,
        "motion_held": 0.25,
    }
    with pytest.raises(ValueError, match="Both REST and motion"):
        ec.action_metrics(expected[:2], supplied[:2])


def test_evaluate_and_command_line_exports(example, monkeypatch, tmp_path):
    pytest.importorskip("sklearn")

    def fake_loader(subjects, task, data_dir):
        assert list(subjects) == list(range(1, 7))
        assert task == ec.TASKS["longitudinal"]
        return example

    monkeypatch.setattr(ec, "load_command_features", fake_loader)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eeg_commands",
            "--task",
            "longitudinal",
            "--subjects",
            "1-6",
            "--output-dir",
            str(tmp_path),
        ],
    )
    ec.main()
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["runs"] == [6, 10, 14]
    assert summary["trials"] == 36
    assert summary["cue_counts"] == {"REST": 12, "BOTH_FISTS": 12, "BOTH_FEET": 12}
    metrics = summary["participant_mean_by_policy"]
    assert metrics["forced_binary_motion"]["rest_false_motion"] == 1
    assert metrics["three_class_abstention"]["rest_false_motion"] == 0
    with (tmp_path / "trials.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 36
    assert {"rest_probability", "forward_probability", "reverse_probability"} <= set(rows[0])
    assert all(
        np.isclose(
            float(row["rest_probability"])
            + float(row["forward_probability"])
            + float(row["reverse_probability"]),
            1.0,
        )
        for row in rows
    )
    assert {row["three_class_abstention"] for row in rows} == {"HOLD", "FORWARD", "REVERSE"}
    assert {row["hold_reason"] for row in rows} == {"", "predicted_rest"}


def test_extract_features_from_mock_edf(monkeypatch, tmp_path):
    mne = pytest.importorskip("mne")
    pytest.importorskip("scipy")
    from mne.datasets import eegbci

    raw = mne.io.RawArray(
        np.random.default_rng(7).normal(0, 1e-6, (2, 160 * 13)),
        mne.create_info(["C3", "C4"], 160, "eeg"),
        verbose=False,
    )
    raw.set_annotations(mne.Annotations([0, 4, 8], [4, 4, 4], ["T0", "T1", "T2"]))
    monkeypatch.setattr(
        eegbci, "load_data", lambda subject, runs, **kw: list(map(Path, map(str, runs)))
    )
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *a, **kw: raw.copy())
    features, labels, groups, origins = ec.load_command_features(
        [1], ec.TASKS["steering"], tmp_path
    )
    assert features.shape == (9, 4) and np.all(np.isfinite(features))
    assert np.array_equal(labels, np.tile([0, 1, 2], 3))
    assert np.all(groups == 1)
    assert origins == [(run, sample) for run in (4, 8, 12) for sample in (160, 800, 1440)]
