import os

import numpy as np
import pytest

from neurosafe import milimbeeg_dataset as milimb


def test_loader_extracts_rest_and_bilateral_hand_closing(tmp_path):
    mne = pytest.importorskip("mne")
    rng = np.random.default_rng(7)
    channel_names = [
        "FC5", "F3", "Fz", "F4", "FC6", "FC1", "FC2", "Cz",
        "T7", "CP5", "C3", "CP1", "CP2", "C4", "CP6", "T8",
    ]
    info = mne.create_info(channel_names, sfreq=125.0, ch_types=["eeg"] * 16)
    signal = rng.normal(scale=1e-6, size=(16, 1500))
    raw = mne.io.RawArray(signal, info, verbose="ERROR")
    raw.set_annotations(
        mne.Annotations(
            onset=[0.0, 4.0, 8.0],
            duration=[0.0, 0.0, 0.0],
            description=["clh", "crh", "rest"],
        )
    )

    previous_mne_data = os.environ.get("MNE_DATA")
    previous_provider = os.environ.get("MOABB_DOWNLOAD_PROVIDER")

    class FakeDataset:
        def get_data(self, subjects, cache_config):
            assert subjects == [1]
            assert cache_config["path"] == str(tmp_path.resolve())
            assert os.environ["MNE_DATA"] == str(tmp_path.resolve())
            assert os.environ["MOABB_DOWNLOAD_PROVIDER"] == "nemar"
            return {1: {"0": {"0": raw}}}

    x, y, groups, origins = milimb.load_milimbeeg_hand_epochs(
        subjects=[1],
        data_dir=tmp_path,
        dataset=FakeDataset(),
    )

    assert x.shape == (3, 16, 500)
    assert y.tolist() == [1, 2, 0]
    assert groups.tolist() == [1, 1, 1]
    assert [row["true_intent"] for row in origins] == [
        "CLOSE_LEFT_HAND",
        "CLOSE_RIGHT_HAND",
        "REST",
    ]
    assert os.environ.get("MNE_DATA") == previous_mne_data
    assert os.environ.get("MOABB_DOWNLOAD_PROVIDER") == previous_provider


def test_loader_rejects_invalid_subjects(tmp_path):
    with pytest.raises(ValueError, match="between 1 and 60"):
        milimb.load_milimbeeg_hand_epochs(subjects=[0], data_dir=tmp_path)


def test_cross_subject_evaluation_writes_hand_reports(tmp_path, monkeypatch):
    rng = np.random.default_rng(21)
    groups = np.repeat(np.arange(1, 6), 30)
    labels = np.tile(np.repeat([0, 1, 2], 10), 5)
    scales = np.choose(labels, [0.25, 1.0, 2.5])
    x = rng.normal(size=(len(labels), 16, 250)).astype(np.float32)
    x *= scales[:, None, None]
    origins = [
        {
            "subject": int(subject),
            "session": "0",
            "run": "0",
            "trial_index": index,
            "event_sample": index * 500,
            "true_intent": milimb.HAND_CLASS_NAMES[int(label)],
        }
        for index, (subject, label) in enumerate(zip(groups, labels, strict=True))
    ]
    monkeypatch.setattr(
        milimb,
        "load_milimbeeg_hand_epochs",
        lambda requested_subjects, data_dir: (x, labels, groups, origins),
    )

    result = milimb.run_milimbeeg_hand_evaluation(
        subjects=range(1, 6),
        data_dir=tmp_path / "cache",
        output_dir=tmp_path / "reports",
    )

    assert result["subjects"] == [1, 2, 3, 4, 5]
    assert result["trials"] == len(labels)
    assert result["mean_balanced_accuracy"] > 0.9
    assert result["mean_false_movement_during_rest_rate"] < 0.1
    assert (tmp_path / "reports" / "participant_results.csv").is_file()
    assert (tmp_path / "reports" / "predictions.csv").is_file()
    assert (tmp_path / "reports" / "milimbeeg_hand_intent.joblib").is_file()
    assert (tmp_path / "reports" / "summary.json").is_file()
