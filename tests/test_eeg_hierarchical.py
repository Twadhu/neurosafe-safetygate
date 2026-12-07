import csv
import json

import numpy as np
import pytest

from neurosafe import eeg_hierarchical as eh


def synthetic_trials(subjects=8, trials_per_class=6, seed=29):
    rng = np.random.default_rng(seed)
    class_centres = np.asarray(
        [
            [-1.6, -1.2, -0.8, 0.0, 0.0, 0.0, 0.2, -0.2],
            [1.8, 0.1, 0.4, 1.0, -0.5, 0.2, 0.1, 0.0],
            [0.1, 1.8, -0.4, -0.5, 1.0, 0.3, 0.0, 0.2],
        ]
    )
    features, labels, groups, origins = [], [], [], []
    for subject in range(1, subjects + 1):
        participant_shift = rng.normal(0, 0.12, size=class_centres.shape[1])
        for label in range(3):
            samples = class_centres[label] + participant_shift + rng.normal(
                0, 0.28, size=(trials_per_class, class_centres.shape[1])
            )
            features.extend(samples)
            labels.extend([label] * trials_per_class)
            groups.extend([subject] * trials_per_class)
            origins.extend(
                {"participant": subject, "trial": index, "cue": label}
                for index in range(trials_per_class)
            )
    return (
        np.asarray(features, dtype=float),
        np.asarray(labels, dtype=int),
        np.asarray(groups, dtype=int),
        origins,
    )


def test_multiscale_epoch_features_create_temporal_band_features():
    rng = np.random.default_rng(5)
    epochs = rng.normal(size=(5, 6, 320))
    channels = ["C3", "C4", "FC3", "FC4", "CP3", "CP4"]
    features = eh.extract_multiscale_epoch_features(epochs, 125.0, channels)
    assert features.shape == (5, 54)
    assert np.isfinite(features).all()


@pytest.mark.parametrize(
    "epochs,sampling_rate,channels,error",
    [
        (np.ones((2, 20)), 125.0, None, "shape"),
        (np.full((2, 4, 200), np.nan), 125.0, None, "finite"),
        (np.ones((2, 4, 200)), 50.0, None, "sampling_rate"),
        (np.ones((2, 4, 200)), 125.0, ["C3"], "channel_names"),
        (np.ones((2, 4, 60)), 125.0, None, "90 samples"),
    ],
)
def test_multiscale_epoch_features_reject_invalid_input(
    epochs, sampling_rate, channels, error
):
    with pytest.raises(ValueError, match=error):
        eh.extract_multiscale_epoch_features(epochs, sampling_rate, channels)


def test_subject_roles_are_disjoint_and_cover_every_trial():
    groups = np.repeat(np.arange(1, 9), 3)
    seen = []
    for masks, held_out, selection, calibration, fit in eh._subject_roles(groups):
        fit_mask, selection_mask, calibration_mask, test_mask = masks
        role_sets = [
            set(groups[mask])
            for mask in (fit_mask, selection_mask, calibration_mask, test_mask)
        ]
        assert all(
            not left & right
            for i, left in enumerate(role_sets)
            for right in role_sets[i + 1 :]
        )
        assert held_out not in set(fit) | set(selection) | set(calibration)
        assert len(selection) == 2
        assert len(calibration) == 2
        assert np.all(np.sum(np.stack(masks).astype(int), axis=0) == 1)
        seen.append(held_out)
    assert seen == list(range(1, 9))
    with pytest.raises(ValueError, match="at least eight"):
        list(eh._subject_roles(np.repeat([1, 2, 3, 4, 5, 6], 2)))


def test_motion_threshold_respects_false_motion_budget():
    threshold = eh.select_motion_threshold(
        np.asarray([0, 0, 1, 1]),
        np.asarray([0.1, 0.8, 0.7, 0.95]),
        np.asarray([1, 1, 1, 1]),
        maximum_false_motion_rate=0.0,
    )
    assert threshold >= 0.8
    with pytest.raises(ValueError, match="REST and movement"):
        eh.select_motion_threshold(
            np.asarray([1, 1]),
            np.asarray([0.8, 0.9]),
            np.asarray([1, 1]),
        )


def test_direction_threshold_respects_wrong_direction_budget():
    threshold = eh.select_direction_threshold(
        np.asarray([1, 2, 2, 2]),
        np.asarray([[0.9, 0.1], [0.6, 0.4], [0.1, 0.9], [0.2, 0.8]]),
        np.asarray([1, 1, 1, 1]),
        maximum_wrong_direction_rate=0.0,
    )
    assert threshold >= 0.8
    with pytest.raises(ValueError, match="sum to 1"):
        eh.select_direction_threshold(
            np.asarray([1, 2]),
            np.asarray([[0.9, 0.2], [0.1, 0.9]]),
            np.asarray([1, 1]),
        )


def test_motion_threshold_protects_the_worst_calibration_participant():
    threshold = eh.select_motion_threshold(
        np.asarray([0, 1, 0, 1]),
        np.asarray([0.95, 0.90, 0.10, 0.90]),
        np.asarray([1, 1, 2, 2]),
        maximum_false_motion_rate=0.50,
    )
    assert threshold > 0.95


def test_direction_threshold_protects_the_worst_calibration_participant():
    threshold = eh.select_direction_threshold(
        np.asarray([1, 2, 1, 2]),
        np.asarray(
            [
                [0.99, 0.01],
                [0.99, 0.01],
                [0.99, 0.01],
                [0.01, 0.99],
            ]
        ),
        np.asarray([1, 1, 2, 2]),
        maximum_wrong_direction_rate=0.25,
    )
    assert threshold > 0.99


def test_single_stage_threshold_uses_the_same_false_motion_budget():
    threshold = eh.select_single_stage_threshold(
        np.asarray([0, 0, 1, 2]),
        np.asarray(
            [
                [0.3, 0.6, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.8, 0.1],
                [0.1, 0.1, 0.8],
            ]
        ),
        maximum_false_motion_rate=0.0,
    )
    assert threshold >= 0.8


def test_threshold_helpers_validate_shapes_ranges_and_probabilities():
    with pytest.raises(ValueError, match="aligned vectors"):
        eh.select_motion_threshold(
            np.asarray([0, 1]), np.asarray([0.8]), np.asarray([1, 1])
        )
    with pytest.raises(ValueError, match="finite values"):
        eh.select_motion_threshold(
            np.asarray([0, 1]), np.asarray([np.nan, 0.8]), np.asarray([1, 1])
        )
    with pytest.raises(ValueError, match="must be in"):
        eh.select_motion_threshold(
            np.asarray([0, 1]), np.asarray([0.1, 0.9]), np.asarray([1, 1]), 1.5
        )
    with pytest.raises(ValueError, match="shape"):
        eh.select_direction_threshold(
            np.asarray([1, 2]), np.asarray([0.9, 0.1]), np.asarray([1, 1])
        )
    with pytest.raises(ValueError, match="aligned"):
        eh.select_direction_threshold(
            np.asarray([1, 2]), np.asarray([[0.9, 0.1], [0.1, 0.9]]), np.asarray([1])
        )
    with pytest.raises(ValueError, match="finite values"):
        eh.select_direction_threshold(
            np.asarray([1, 2]),
            np.asarray([[np.nan, 0.1], [0.1, 0.9]]),
            np.asarray([1, 1]),
        )
    with pytest.raises(ValueError, match="must be in"):
        eh.select_direction_threshold(
            np.asarray([1, 2]),
            np.asarray([[0.9, 0.1], [0.1, 0.9]]),
            np.asarray([1, 1]),
            1.2,
        )
    with pytest.raises(ValueError, match="both LEFT and RIGHT"):
        eh.select_direction_threshold(
            np.asarray([1, 1]),
            np.asarray([[0.9, 0.1], [0.8, 0.2]]),
            np.asarray([1, 1]),
        )
    with pytest.raises(ValueError, match="each calibration participant"):
        eh.select_motion_threshold(
            np.asarray([0, 1, 1, 1]),
            np.asarray([0.1, 0.9, 0.8, 0.7]),
            np.asarray([1, 1, 2, 2]),
        )
    with pytest.raises(ValueError, match="must contain LEFT and RIGHT"):
        eh.select_direction_threshold(
            np.asarray([1, 2, 2]),
            np.asarray([[0.9, 0.1], [0.1, 0.9], [0.2, 0.8]]),
            np.asarray([1, 1, 2]),
        )
    with pytest.raises(ValueError, match="shape"):
        eh.select_single_stage_threshold(
            np.asarray([0, 1]), np.asarray([[0.5, 0.5], [0.2, 0.8]])
        )
    with pytest.raises(ValueError, match="sum to 1"):
        eh.select_single_stage_threshold(
            np.asarray([0, 1]),
            np.asarray([[0.5, 0.4, 0.1], [0.2, 0.7, 0.2]]),
        )


def test_probability_and_origin_helpers_cover_supported_forms():
    features, labels, _groups, _origins = synthetic_trials(subjects=8)
    deps = eh._dependencies()
    model = deps["factories"]["logistic_c_0.3"]().fit(features, labels)
    probabilities = eh._class_probability(model, features[:3], 1)
    assert probabilities.shape == (3,)
    with pytest.raises(ValueError, match="does not contain class"):
        eh._class_probability(model, features[:3], 8)
    assert eh._origin_fields({"participant": 2}) == {"participant": 2}
    assert eh._origin_fields((4, 320)) == {"run": 4, "start_sample": 320}
    assert eh._origin_fields("unknown") == {"trial_origin": "unknown"}


def test_hierarchical_benchmark_rejects_misaligned_and_incomplete_data(tmp_path):
    features, labels, groups, origins = synthetic_trials(subjects=8)
    with pytest.raises(ValueError, match="finite two-dimensional"):
        eh.run_hierarchical_benchmark(
            np.asarray([1.0]), labels, groups, origins, tmp_path,
            dataset="fixture", task="fixture"
        )
    with pytest.raises(ValueError, match="equal trial counts"):
        eh.run_hierarchical_benchmark(
            features, labels, groups, origins[:-1], tmp_path,
            dataset="fixture", task="fixture"
        )
    with pytest.raises(ValueError, match="class_names"):
        eh.run_hierarchical_benchmark(
            features, labels, groups, origins, tmp_path,
            dataset="fixture", task="fixture", class_names=("REST", "LEFT")
        )
    with pytest.raises(ValueError, match="false_motion_rate"):
        eh.run_hierarchical_benchmark(
            features, labels, groups, origins, tmp_path,
            dataset="fixture", task="fixture", maximum_false_motion_rate=2.0
        )
    incomplete = labels.copy()
    incomplete[groups == 1] = 0
    with pytest.raises(ValueError, match="participant 1"):
        eh.run_hierarchical_benchmark(
            features, incomplete, groups, origins, tmp_path,
            dataset="fixture", task="fixture"
        )


def test_hierarchical_benchmark_trains_tests_and_saves_models(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")
    features, labels, groups, origins = synthetic_trials(subjects=8)
    result = eh.run_hierarchical_benchmark(
        features,
        labels,
        groups,
        origins,
        tmp_path,
        dataset="synthetic test fixture",
        task="REST_LEFT_RIGHT",
    )
    assert result["trials"] == len(labels)
    assert len(result["subjects"]) == 8
    assert result["feature_count"] == features.shape[1]
    assert sum(result["decision_reason_counts"].values()) == len(labels)
    assert set(result["comparison"]) == {"single", "hierarchical"}
    assert result["comparison"]["hierarchical"]["motion_coverage"]["mean"] > 0.0
    assert result["comparison"]["hierarchical"]["rest_false_motion"]["mean"] <= 0.10
    assert result["comparison"]["hierarchical"]["accepted_wrong_direction_rate"]["mean"] <= 0.20
    assert "worst_participant_risk" in result["comparison"]["hierarchical"]
    assert 0.0 <= result["comparison"]["hierarchical"]["worst_participant_risk"][
        "rest_false_motion"
    ] <= 1.0
    assert (tmp_path / "participant_results.csv").is_file()
    assert (tmp_path / "predictions.csv").is_file()
    assert (tmp_path / "hierarchical_eeg_decoder.joblib").is_file()
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["evaluation"].startswith("Leave-one-participant-out")
    assert len(result["confusion_matrices"]["hierarchical"]) == 3


def test_low_quality_trials_are_excluded_from_fit_and_forced_to_hold(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")
    features, labels, groups, origins = synthetic_trials(subjects=8)
    for index, origin in enumerate(origins):
        if origin["cue"] == 1 and origin["trial"] == 0:
            origin["signal_quality_ok"] = False
            origin["bad_channel_fraction"] = 0.5
            features[index] = np.nan
        else:
            origin["signal_quality_ok"] = True
    result = eh.run_hierarchical_benchmark(
        features,
        labels,
        groups,
        origins,
        tmp_path,
        dataset="synthetic quality fixture",
        task="REST_LEFT_RIGHT",
    )
    assert result["decision_reason_counts"]["signal_quality_rejected"] == 8
    assert result["signal_quality"]["rejected_trials"] == 8
    assert sum(result["decision_reason_counts"].values()) == len(labels)
    with (tmp_path / "predictions.csv").open(encoding="utf-8") as stream:
        rejected = [row for row in csv.DictReader(stream) if row["signal_quality_ok"] == "False"]
    assert len(rejected) == 8
    assert all(row["single_stage_action"] == "REST" for row in rejected)
    assert all(row["hierarchical_action"] == "REST" for row in rejected)
    import joblib

    model = joblib.load(tmp_path / "hierarchical_eeg_decoder.joblib")
    assert model["fit_quality_approved_trials"] == len(labels) - 8


def test_hierarchical_benchmark_supports_rest_baseline_adaptation(tmp_path):
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")
    features, labels, groups, origins = synthetic_trials(
        subjects=8, trials_per_class=7, seed=41
    )
    result = eh.run_hierarchical_benchmark(
        features,
        labels,
        groups,
        origins,
        tmp_path,
        dataset="synthetic adaptation fixture",
        task="REST_LEFT_RIGHT",
        rest_baseline_trials=5,
    )
    assert result["trials"] == len(labels) - 8 * 5
    assert result["personalization"]["rest_trials_per_subject"] == 5
    assert result["personalization"]["calibration_trials_excluded"] == 40
    assert result["personalization"]["scored_trials"] == len(labels) - 40
    assert "REST-baseline-calibrated" in result["feature_profile"]
    assert len(result["subjects"]) == 8


def test_hierarchical_benchmark_rejects_invalid_trial_labels(tmp_path):
    features, labels, groups, origins = synthetic_trials(subjects=8)
    labels[0] = 9
    with pytest.raises(ValueError, match="labels 0=REST"):
        eh.run_hierarchical_benchmark(
            features, labels, groups, origins, tmp_path, dataset="fixture", task="fixture"
        )


def test_physionet_wrapper_uses_the_requested_task(monkeypatch, tmp_path):
    features, labels, groups, origins = synthetic_trials(subjects=8)
    captured = {}

    monkeypatch.setattr(
        eh,
        "load_multiscale_command_features",
        lambda subjects, task, data_dir: (features, labels, groups, origins),
    )

    def fake_runner(*args, **kwargs):
        captured.update(kwargs)
        return {"task": kwargs["task"], "feature_count": args[0].shape[1]}

    monkeypatch.setattr(eh, "run_hierarchical_benchmark", fake_runner)
    result = eh.run_physionet_hierarchical_benchmark(
        range(1, 9),
        task="longitudinal",
        data_dir=tmp_path,
        output_dir=tmp_path / "out",
        rest_baseline_trials=5,
    )
    assert result["task"] == "longitudinal"
    assert captured["class_names"] == ("HOLD", "FORWARD", "REVERSE")
    assert captured["rest_baseline_trials"] == 5
    with pytest.raises(ValueError, match="Unsupported PhysioNet task"):
        eh.run_physionet_hierarchical_benchmark([1, 2, 3], task="unknown")


def test_milimbeeg_wrapper_extracts_features_and_maps_actions(monkeypatch, tmp_path):
    from neurosafe import milimbeeg_dataset

    epochs = np.ones((24, 16, 500))
    labels = np.tile([0, 1, 2], 8)
    groups = np.repeat(np.arange(1, 9), 3)
    origins = [{"participant": int(group)} for group in groups]
    captured = {}

    monkeypatch.setattr(
        milimbeeg_dataset,
        "load_milimbeeg_hand_epochs",
        lambda subjects, data_dir: (epochs, labels, groups, origins),
    )
    monkeypatch.setattr(
        eh,
        "extract_multiscale_epoch_features",
        lambda values, sampling_rate: np.ones((len(values), 12)),
    )

    def fake_runner(*args, **kwargs):
        captured.update(kwargs)
        return {"dataset": kwargs["dataset"]}

    monkeypatch.setattr(eh, "run_hierarchical_benchmark", fake_runner)
    result = eh.run_milimbeeg_hierarchical_benchmark(
        range(1, 9), tmp_path, tmp_path / "out", rest_baseline_trials=5
    )
    assert result["dataset"] == "MILimbEEG / NEMAR nm000328"
    assert captured["class_names"] == (
        "HOLD",
        "CLOSE_LEFT_HAND",
        "CLOSE_RIGHT_HAND",
    )
    assert captured["rest_baseline_trials"] == 5
