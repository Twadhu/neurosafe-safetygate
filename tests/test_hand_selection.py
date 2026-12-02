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
