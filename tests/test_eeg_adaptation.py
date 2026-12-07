import numpy as np
import pytest

from neurosafe.eeg_adaptation import (
    RestBaselineAdapter,
    assess_eeg_window_quality,
    normalize_subjects_with_rest_baseline,
)


def test_rest_baseline_adapter_uses_robust_median_and_mad():
    rest = np.asarray(
        [
            [10.0, 20.0, 30.0],
            [10.2, 19.8, 30.1],
            [9.8, 20.2, 29.9],
            [10.1, 20.1, 30.2],
            [9.9, 19.9, 29.8],
            [100.0, -100.0, 500.0],
            [-100.0, 100.0, -500.0],
        ]
    )
    adapter = RestBaselineAdapter().fit(rest)
    transformed = adapter.transform(rest[:5])
    assert transformed.shape == (5, 3)
    assert np.allclose(np.median(transformed[:5], axis=0), 0.0, atol=1e-8)
    assert np.isfinite(transformed).all()
    assert adapter.diagnostics()["feature_count"] == 3


def test_rest_baseline_adapter_requires_valid_calibration_data():
    with pytest.raises(ValueError, match="at least 5"):
        RestBaselineAdapter().fit(np.ones((4, 3)))
    with pytest.raises(ValueError, match="finite"):
        RestBaselineAdapter().fit(np.full((5, 3), np.nan))
    with pytest.raises(ValueError, match="two-dimensional"):
        RestBaselineAdapter().fit(np.ones(10))
    with pytest.raises(RuntimeError, match="must be fitted"):
        RestBaselineAdapter().transform(np.ones(3))


def test_online_drift_updates_only_on_confirmed_quality_checked_rest():
    rest = np.asarray(
        [
            [0.0, 0.1, -0.1],
            [0.1, 0.0, 0.0],
            [-0.1, -0.1, 0.1],
            [0.0, 0.0, 0.1],
            [0.1, -0.1, 0.0],
        ]
    )
    adapter = RestBaselineAdapter(learning_rate=0.2).fit(rest)
    initial = adapter.center_.copy()
    shifted_rest = initial + adapter.scale_ * 1.0

    not_confirmed = adapter.observe_rest(
        shifted_rest, confirmed_rest=False, quality_ok=True
    )
    assert not not_confirmed["updated"]
    assert not_confirmed["reason"] == "rest_not_confirmed"
    assert np.array_equal(adapter.center_, initial)

    poor_quality = adapter.observe_rest(
        shifted_rest, confirmed_rest=True, quality_ok=False
    )
    assert not poor_quality["updated"]
    assert poor_quality["reason"] == "signal_quality_rejected"
    assert np.array_equal(adapter.center_, initial)

    accepted = adapter.observe_rest(
        shifted_rest, confirmed_rest=True, quality_ok=True
    )
    assert accepted["updated"]
    assert accepted["reason"] == "baseline_updated"
    assert np.all(adapter.center_ > initial)
    assert adapter.update_count == 1


def test_extreme_drift_is_rejected_without_moving_baseline():
    rest = np.zeros((5, 4))
    adapter = RestBaselineAdapter().fit(rest)
    initial = adapter.center_.copy()
    result = adapter.observe_rest(
        np.full(4, 100.0), confirmed_rest=True, quality_ok=True
    )
    assert not result["updated"]
    assert result["reason"] == "extreme_drift_sample"
    assert np.array_equal(adapter.center_, initial)
    assert adapter.rejected_update_count == 1


def test_large_cumulative_baseline_shift_requests_recalibration():
    rest = np.zeros((5, 2))
    adapter = RestBaselineAdapter(
        learning_rate=0.25,
        maximum_step_scale=1.0,
        maximum_baseline_shift=0.1,
    ).fit(rest)
    shifted = np.full(2, 0.05)
    result = adapter.observe_rest(shifted, confirmed_rest=True, quality_ok=True)
    assert result["updated"]
    assert result["recalibration_required"]
    center_after_shift = adapter.center_.copy()

    frozen = adapter.observe_rest(
        shifted, confirmed_rest=True, quality_ok=True
    )
    assert not frozen["updated"]
    assert frozen["reason"] == "recalibration_required"
    assert np.array_equal(adapter.center_, center_after_shift)


def test_subject_baseline_normalization_excludes_calibration_trials():
    features = []
    labels = []
    groups = []
    origins = []
    for subject, baseline in ((1, 10.0), (2, -7.0)):
        for trial in range(7):
            label = 0 if trial < 5 else trial - 4
            if label == 0:
                vector = [baseline + trial * 0.01, baseline * 2 + trial * 0.02]
            elif label == 1:
                vector = [baseline + 2.0, baseline * 2 + 3.0]
            else:
                vector = [baseline - 2.0, baseline * 2 - 3.0]
            features.append(vector)
            labels.append(label)
            groups.append(subject)
            origins.append(
                {
                    "participant": subject,
                    "run": 4,
                    "start_sample": (6 - trial) * 100,
                }
            )

    normalized, evaluation_mask, metadata = normalize_subjects_with_rest_baseline(
        np.asarray(features),
        np.asarray(labels),
        np.asarray(groups),
        origins,
        rest_trials_per_subject=5,
    )

    assert normalized.shape == (14, 2)
    assert int(np.sum(~evaluation_mask)) == 10
    assert int(np.sum(evaluation_mask)) == 4
    assert np.allclose(np.median(normalized[:5], axis=0), 0.0, atol=1e-8)
    assert np.allclose(np.median(normalized[7:12], axis=0), 0.0, atol=1e-8)
    assert metadata["calibration_trials_excluded"] == 10
    assert metadata["scored_trials"] == 4
    assert [item["participant"] for item in metadata["participants"]] == [1, 2]


def test_subject_normalization_rejects_missing_rest_calibration():
    features = np.ones((8, 3))
    labels = np.asarray([0, 0, 0, 0, 1, 2, 1, 2])
    groups = np.ones(8, dtype=int)
    origins = [{"trial_index": index} for index in range(8)]
    with pytest.raises(ValueError, match="4 REST trials"):
        normalize_subjects_with_rest_baseline(
            features, labels, groups, origins, rest_trials_per_subject=5
        )


def test_subject_normalization_requires_aligned_data_and_valid_budget():
    with pytest.raises(ValueError, match="origins must align"):
        normalize_subjects_with_rest_baseline(
            np.ones((6, 2)),
            np.asarray([0, 0, 0, 0, 1, 2]),
            np.ones(6),
            [],
        )
    with pytest.raises(ValueError, match="at least 5"):
        normalize_subjects_with_rest_baseline(
            np.ones((6, 2)),
            np.asarray([0, 0, 0, 0, 1, 2]),
            np.ones(6),
            [{} for _ in range(6)],
            rest_trials_per_subject=4,
        )



def test_signal_quality_screen_detects_flatline_and_high_amplitude_channels():
    time = np.linspace(0.0, 1.0, 500)
    clean = 10e-6 * np.sin(2 * np.pi * 10 * time)
    epochs = np.tile(clean, (8, 1))
    epochs[0] = 0.0
    epochs[1] = 500e-6 * np.sin(2 * np.pi * 10 * time)

    accepted = assess_eeg_window_quality(
        epochs, maximum_bad_channel_fraction=0.25
    )
    assert accepted["signal_quality_ok"]
    assert accepted["bad_channel_count"] == 2

    epochs[2] = 600e-6 * np.sin(2 * np.pi * 10 * time)
    rejected = assess_eeg_window_quality(
        epochs, maximum_bad_channel_fraction=0.25
    )
    assert not rejected["signal_quality_ok"]
    assert rejected["signal_quality_reason"] == "too_many_flat_or_high_amplitude_channels"


def test_signal_quality_screen_fails_closed_on_non_finite_samples():
    epoch = np.ones((8, 100), dtype=float) * 10e-6
    epoch[0, 10] = np.nan
    result = assess_eeg_window_quality(epoch)
    assert not result["signal_quality_ok"]
    assert result["signal_quality_reason"] == "non_finite_samples"
    assert result["bad_channel_fraction"] == 1.0


def test_signal_quality_screen_rejects_invalid_window_and_limits():
    with pytest.raises(ValueError, match="shape"):
        assess_eeg_window_quality(np.ones(100))
    with pytest.raises(ValueError, match="peak-to-peak limits"):
        assess_eeg_window_quality(np.ones((8, 100)), minimum_peak_to_peak_uv=250)
    with pytest.raises(ValueError, match="maximum_bad_channel_fraction"):
        assess_eeg_window_quality(np.ones((8, 100)), maximum_bad_channel_fraction=1.5)


def test_rest_baseline_ignores_quality_rejected_calibration_trials():
    features = np.asarray(
        [
            [1.0, 2.0],
            [2.0, 3.0],
            [3.0, 4.0],
            [4.0, 5.0],
            [5.0, 6.0],
            [np.nan, np.nan],
            [8.0, 9.0],
        ]
    )
    labels = np.asarray([0, 0, 0, 0, 0, 0, 1])
    groups = np.ones(7, dtype=int)
    origins = [
        {"trial_index": index, "signal_quality_ok": index != 5}
        for index in range(7)
    ]
    normalized, evaluation_mask, metadata = normalize_subjects_with_rest_baseline(
        features, labels, groups, origins, rest_trials_per_subject=5
    )
    assert np.allclose(np.median(normalized[:5], axis=0), 0.0, atol=1e-8)
    assert not evaluation_mask[:5].any()
    assert evaluation_mask[5]
    assert np.array_equal(normalized[5], np.zeros(2))
    assert metadata["calibration_trials_excluded"] == 5



def test_rest_block_adaptation_tracks_scale_with_bounded_updates():
    rest = np.asarray(
        [
            [-2.0, -2.0],
            [-1.0, -1.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 2.0],
        ]
    )
    adapter = RestBaselineAdapter(
        learning_rate=0.2,
        maximum_step_scale=0.25,
    ).fit(rest)
    initial_center = adapter.center_.copy()
    initial_scale = adapter.scale_.copy()
    shifted_and_scaled = rest * 2.0 + np.asarray([0.2, -0.2])

    result = adapter.observe_rest_block(
        shifted_and_scaled,
        confirmed_rest=True,
        quality_ok=True,
    )

    assert result["updated"]
    assert result["scale_updated"]
    assert result["reason"] == "baseline_and_scale_updated"
    assert np.all(adapter.center_ != initial_center)
    assert np.all(adapter.scale_ > initial_scale)
    assert adapter.scale_update_count == 1
    assert adapter.diagnostics()["maximum_scale_ratio"] == 4.0


def test_rest_block_adaptation_rejects_unconfirmed_and_poor_quality_blocks():
    rest = np.asarray([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
    adapter = RestBaselineAdapter().fit(rest)
    initial_center = adapter.center_.copy()
    initial_scale = adapter.scale_.copy()

    unconfirmed = adapter.observe_rest_block(
        rest + 0.5,
        confirmed_rest=False,
        quality_ok=True,
    )
    rejected_quality = adapter.observe_rest_block(
        rest + 0.5,
        confirmed_rest=True,
        quality_ok=False,
    )

    assert not unconfirmed["updated"]
    assert unconfirmed["reason"] == "rest_not_confirmed"
    assert not rejected_quality["updated"]
    assert rejected_quality["reason"] == "signal_quality_rejected"
    assert np.array_equal(adapter.center_, initial_center)
    assert np.array_equal(adapter.scale_, initial_scale)
    assert adapter.scale_update_count == 0


def test_rest_block_adaptation_rejects_extreme_scale_change():
    rest = np.asarray([[-2.0], [-1.0], [0.0], [1.0], [2.0]])
    adapter = RestBaselineAdapter().fit(rest)
    initial_center = adapter.center_.copy()
    initial_scale = adapter.scale_.copy()

    result = adapter.observe_rest_block(
        rest * 10.0,
        confirmed_rest=True,
        quality_ok=True,
    )

    assert not result["updated"]
    assert result["reason"] == "extreme_scale_drift"
    assert not result["scale_updated"]
    assert np.array_equal(adapter.center_, initial_center)
    assert np.array_equal(adapter.scale_, initial_scale)
    assert adapter.rejected_update_count == 1


def test_rest_block_adaptation_validates_trial_count_and_feature_shape():
    adapter = RestBaselineAdapter().fit(np.ones((5, 2)))
    with pytest.raises(ValueError, match="fitted feature dimension"):
        adapter.observe_rest_block(
            np.ones((5, 3)),
            confirmed_rest=True,
            quality_ok=True,
        )
    with pytest.raises(ValueError, match="at least 5"):
        adapter.observe_rest_block(
            np.ones((4, 2)),
            confirmed_rest=True,
            quality_ok=True,
        )
