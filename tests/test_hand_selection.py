import numpy as np
import pytest

from neurosafe.hand_selection import (
    discover_bciciv2a_training_files,
    event_id_by_dataset_code,
    select_hand_events,
)


def test_event_descriptions_are_mapped_to_original_gdf_codes():
    mapping = event_id_by_dataset_code(
        {
            "Stimulus/S 769": 1,
            "Stimulus/S 770": 2,
            "Stimulus/S 771": 3,
            "Stimulus/S 1023": 4,
        }
    )
    assert mapping == {769: 1, 770: 2, 771: 3, 1023: 4}


def test_hand_event_selection_excludes_rejected_trial_marker():
    events = np.array(
        [
            [900, 0, 3],   # Rejected-trial marker inside the first trial.
            [1000, 0, 1],  # Left hand, rejected.
            [3000, 0, 2],  # Right hand, retained.
            [5000, 0, 1],  # Left hand, retained.
        ],
        dtype=int,
    )
    selected, labels, rejected = select_hand_events(
        events,
        {"769": 1, "770": 2, "1023": 3},
        sampling_rate_hz=250,
    )

    assert selected[:, 2].tolist() == [2, 1]
    assert labels.tolist() == [1, 0]
    assert rejected == 1


def test_hand_event_selection_requires_both_classes():
    events = np.array([[1000, 0, 1]], dtype=int)
    with pytest.raises(ValueError, match="both event codes"):
        select_hand_events(events, {"769": 1})


def test_training_file_discovery_requires_training_gdf_files(tmp_path):
    for subject in (1, 2):
        (tmp_path / f"A{subject:02d}T.gdf").write_bytes(b"test")

    found = discover_bciciv2a_training_files(tmp_path, subjects=[1, 2])
    assert [subject for subject, _ in found] == [1, 2]
    assert [path.name for _, path in found] == ["A01T.gdf", "A02T.gdf"]

    with pytest.raises(FileNotFoundError, match="A03T.gdf"):
        discover_bciciv2a_training_files(tmp_path, subjects=[3])
    with pytest.raises(ValueError, match="subjects 1 through 9"):
        discover_bciciv2a_training_files(tmp_path, subjects=[10])



def test_load_hand_epochs_with_mocked_gdf_reader(tmp_path, monkeypatch):
    mne = pytest.importorskip("mne")
    from neurosafe import hand_selection as hs

    path = tmp_path / "A01T.gdf"
    path.write_bytes(b"mock gdf")

    class FakeRaw:
        def __init__(self):
            self.info = {"sfreq": 250.0}
            self.ch_names = tuple(f"EEG{i:02d}" for i in range(22))

        def pick(self, picks):
            assert picks == "eeg"
            return self

        def filter(self, low, high, **kwargs):
            assert (low, high) == (8.0, 30.0)
            return self

    class FakeEpochs:
        def __init__(self, raw, events, event_id, **kwargs):
            self.events = events

        def get_data(self, copy=True):
            return np.random.default_rng(7).normal(size=(len(self.events), 22, 500))

    events = np.array(
        [
            [1800, 0, 3],
            [2000, 0, 1],
            [4000, 0, 2],
            [6000, 0, 1],
        ],
        dtype=int,
    )
    event_id = {"769": 1, "770": 2, "1023": 3}
    monkeypatch.setattr(mne.io, "read_raw_gdf", lambda *args, **kwargs: FakeRaw())
    monkeypatch.setattr(
        mne, "events_from_annotations", lambda raw, **kwargs: (events, event_id)
    )
    monkeypatch.setattr(mne, "Epochs", FakeEpochs)

    x, y, groups, origins = hs.load_bciciv2a_hand_epochs(tmp_path, subjects=[1])

    assert x.shape == (2, 22, 500)
    assert y.tolist() == [1, 0]
    assert groups.tolist() == [1, 1]
    assert len(origins) == 2


def test_hand_selection_evaluation_writes_participant_and_trial_reports(
    tmp_path, monkeypatch
):
    from neurosafe import hand_selection as hs

    rng = np.random.default_rng(12)
    groups = np.repeat(np.arange(1, 6), 12)
    y = np.tile([0, 1] * 6, 5)
    x = rng.normal(size=(len(y), 22, 100)).astype(np.float32)
    x[y == 0] *= 0.5
    x[y == 1] *= 2.0
    origins = [
        {
            "subject": int(subject),
            "trial_index": index,
            "cue_sample": index * 100,
            "true_hand": "LEFT_HAND" if label == 0 else "RIGHT_HAND",
            "source_file": f"A{subject:02d}T.gdf",
        }
        for index, (subject, label) in enumerate(zip(groups, y, strict=True))
    ]
    monkeypatch.setattr(
        hs,
        "load_bciciv2a_hand_epochs",
        lambda data_dir, subjects: (x, y, groups, origins),
    )

    result = hs.run_bciciv2a_hand_selection(
        data_dir=tmp_path,
        subjects=range(1, 6),
        output_dir=tmp_path / "reports",
    )

    assert result["subjects"] == [1, 2, 3, 4, 5]
    assert result["trials"] == len(y)
    assert result["mean_balanced_accuracy"] > 0.9
    assert (tmp_path / "reports" / "participant_results.csv").is_file()
    assert (tmp_path / "reports" / "predictions.csv").is_file()
    assert (tmp_path / "reports" / "summary.json").is_file()
