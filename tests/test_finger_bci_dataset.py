import numpy as np
import pytest

from neurosafe.finger_bci_dataset import (
    FINGER_CLASS_SUBSETS,
    discover_finger_bci_files,
    inspect_finger_bci_dataset,
    iter_finger_bci_trials,
    iter_finger_bci_windows,
)


def make_finger_mat(path, labels=(1, 2, 3, 4), sampling_rate=1024):
    scipy_io = pytest.importorskip("scipy.io")
    trial_samples = sampling_rate * 2
    total_samples = trial_samples * len(labels)
    eeg = np.empty((1, 1), dtype=[("data", "O"), ("fsample", "O")])
    eeg["data"][0, 0] = np.random.default_rng(4).normal(
        size=(128, total_samples)
    ).astype(np.float32)
    eeg["fsample"][0, 0] = np.array([[sampling_rate]])

    event = np.empty(
        (1, len(labels) * 2),
        dtype=[("type", "O"), ("sample", "O"), ("value", "O")],
    )
    for index, label in enumerate(labels):
        start_sample = index * trial_samples + 1
        end_sample = (index + 1) * trial_samples + 1
        event["type"][0, index * 2] = np.array(["Target"])
        event["sample"][0, index * 2] = np.array([[start_sample]])
        event["value"][0, index * 2] = np.array([[label]])
        event["type"][0, index * 2 + 1] = np.array(["TrialEnd"])
        event["sample"][0, index * 2 + 1] = np.array([[end_sample]])
        event["value"][0, index * 2 + 1] = np.array([[0]])
    path.parent.mkdir(parents=True, exist_ok=True)
    scipy_io.savemat(path, {"eeg": eeg, "event": event})


def test_published_class_subsets_are_explicit():
    assert FINGER_CLASS_SUBSETS[2] == (1, 4)
    assert FINGER_CLASS_SUBSETS[3] == (1, 2, 4)
    assert FINGER_CLASS_SUBSETS[4] == (1, 2, 3, 4)


def test_discovery_separates_offline_and_online_sessions(tmp_path):
    offline = tmp_path / "S01" / "FingerImagery" / "offline.mat"
    online = tmp_path / "S01" / "FingerImagery_Sess01" / "online.mat"
    make_finger_mat(offline)
    make_finger_mat(online)

    assert discover_finger_bci_files(tmp_path, task="MI", session="offline") == [offline]
    assert discover_finger_bci_files(tmp_path, task="MI", session=1) == [online]
    assert discover_finger_bci_files(tmp_path, task="MI", session="all") == [
        offline,
        online,
    ]


def test_loader_reads_matlab_trials_and_common_average_reference(tmp_path):
    path = tmp_path / "S01" / "FingerImagery" / "offline.mat"
    make_finger_mat(path, labels=(1, 2, 4))

    trials = list(
        iter_finger_bci_trials(
            tmp_path,
            task="MI",
            subjects=[1],
            session="offline",
            class_count=3,
        )
    )

    assert len(trials) == 3
    assert [trial.finger for trial in trials] == ["THUMB", "INDEX", "PINKY"]
    assert all(trial.signal.shape == (128, 2048) for trial in trials)
    assert all(trial.sampling_rate_hz == 1024 for trial in trials)
    assert np.allclose(trials[0].signal.mean(axis=0), 0.0, atol=1e-5)


def test_two_class_loader_keeps_thumb_and_pinky_only(tmp_path):
    path = tmp_path / "S02" / "FingerImagery" / "offline.mat"
    make_finger_mat(path, labels=(1, 2, 3, 4))

    trials = list(
        iter_finger_bci_trials(
            tmp_path,
            task="MI",
            subjects=[2],
            session="offline",
            class_count=2,
        )
    )

    assert [trial.finger for trial in trials] == ["THUMB", "PINKY"]


def test_windowing_resamples_to_100_hz_and_preserves_trial_identity(tmp_path):
    path = tmp_path / "S03" / "FingerImagery" / "offline.mat"
    make_finger_mat(path, labels=(1,))

    trial_iter = iter_finger_bci_trials(
        tmp_path,
        task="MI",
        subjects=[3],
        session="offline",
        class_count=4,
    )
    windows = list(
        iter_finger_bci_windows(
            trial_iter,
            window_seconds=1.0,
            step_seconds=0.5,
            output_sampling_rate_hz=100.0,
        )
    )

    assert len(windows) == 3
    assert all(window.signal.shape == (128, 100) for window in windows)
    assert all(window.sampling_rate_hz == 100.0 for window in windows)
    assert all(window.subject == 3 and window.finger == "THUMB" for window in windows)


def test_inspection_counts_event_metadata_without_loading_eeg(tmp_path):
    path = tmp_path / "S04" / "FingerImagery" / "offline.mat"
    make_finger_mat(path, labels=(1, 2, 3, 4))

    summary = inspect_finger_bci_dataset(
        tmp_path,
        task="MI",
        subjects=[4],
        session="offline",
        class_count=3,
    )

    assert summary["subjects_found"] == [4]
    assert summary["files_found"] == 1
    assert summary["target_trials_by_finger"] == {
        "INDEX": 1,
        "PINKY": 1,
        "THUMB": 1,
    }
    assert summary["target_trials_total"] == 3


def test_invalid_task_and_class_count_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="task must be"):
        discover_finger_bci_files(tmp_path, task="OTHER")
    with pytest.raises(ValueError, match="class_count must be"):
        list(iter_finger_bci_trials(tmp_path, class_count=5))
