import numpy as np
import pytest

from neurosafe.eeg_study import screen_cohort


def test_cohort_screening_preserves_excluded_participant_evidence():
    labels = np.tile([0] * 6 + [1, 2], 3)
    groups = np.repeat([1, 2, 3], 8)
    origins = [{"signal_quality_ok": True} for _ in labels]
    origins[8]["signal_quality_ok"] = False
    origins[23]["signal_quality_ok"] = False

    report = screen_cohort(labels, groups, origins)

    assert report["eligible_subjects"] == [1]
    assert report["excluded_subjects"] == [2, 3]
    assert report["participants"][1]["quality_approved_rest"] == 5
    assert report["participants"][2]["quality_approved_right"] == 0
    with pytest.raises(ValueError, match="align"):
        screen_cohort(labels, groups[:-1], origins)
