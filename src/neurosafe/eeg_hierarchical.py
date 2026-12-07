"""Hierarchical, participant-disjoint EEG training and evaluation.

The decoder first detects REST versus movement, then decodes LEFT versus RIGHT.
Model selection, threshold calibration and final testing use disjoint participants.
"""

from __future__ import annotations

import csv
import itertools
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import numpy as np

from .eeg_adaptation import (
    assess_eeg_window_quality,
    normalize_subjects_with_rest_baseline,
    quality_flags_from_origins,
)
from .eeg_commands import (
    MULTISCALE_BANDS_HZ,
    MULTISCALE_WINDOWS,
    TASKS,
    load_multiscale_command_features,
)
from .eeg_decision import decide_hierarchical_intent
from .metrics import expected_calibration_error, multiclass_brier_score

CLASSES = (0, 1, 2)
DEFAULT_FALSE_MOTION_LIMIT = 0.10
DEFAULT_WRONG_DIRECTION_LIMIT = 0.20
THRESHOLD_GRID = tuple(np.linspace(0.0, 1.0, 101)) + (1.01,)


def _dependencies():
    try:
        import joblib
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
    except ImportError as exc:
        raise RuntimeError(
            "EEG research dependencies are missing. Run: pip install -e '.[eeg]'"
        ) from exc

    def scaled(estimator):
        return make_pipeline(StandardScaler(), estimator)

    factories = {
        "logistic_c_0.03": lambda: scaled(
            LogisticRegression(
                C=0.03, class_weight="balanced", max_iter=3000, random_state=42
            )
        ),
        "logistic_c_0.3": lambda: scaled(
            LogisticRegression(
                C=0.3, class_weight="balanced", max_iter=3000, random_state=42
            )
        ),
        "logistic_c_3": lambda: scaled(
            LogisticRegression(
                C=3.0, class_weight="balanced", max_iter=3000, random_state=42
            )
        ),
        "rbf_svc_c_1": lambda: CalibratedClassifierCV(
            estimator=scaled(
                SVC(
                    C=1.0,
                    kernel="rbf",
                    gamma="scale",
                    class_weight="balanced",
                    random_state=42,
                )
            ),
            method="sigmoid",
            cv=3,
        ),
        "shrinkage_lda": lambda: scaled(
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        ),
    }
    return {
        "joblib": joblib,
        "balanced_accuracy_score": balanced_accuracy_score,
        "confusion_matrix": confusion_matrix,
        "f1_score": f1_score,
        "factories": factories,
    }


def extract_multiscale_epoch_features(
    epochs: np.ndarray,
    sampling_rate_hz: float,
    channel_names: Sequence[str] | None = None,
) -> np.ndarray:
    """Create multi-band, three-window log-variance features from EEG epochs.

    Filtering is performed within each epoch. For continuous PhysioNet runs,
    prefer load_multiscale_command_features, which filters before epoching.
    """

    from scipy.signal import butter, sosfiltfilt

    values = np.asarray(epochs, dtype=float)
    if values.ndim != 3 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("epochs must have shape (trials, channels, samples)")
    if not np.isfinite(values).all():
        raise ValueError("epochs must contain only finite values")
    if not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 60.0:
        raise ValueError("sampling_rate_hz must be finite and greater than 60 Hz")
    if values.shape[-1] < 90:
        raise ValueError("each epoch must contain at least 90 samples")
    if channel_names is not None and len(channel_names) != values.shape[1]:
        raise ValueError("channel_names must match the epoch channel dimension")

    edges = np.linspace(0, values.shape[-1], MULTISCALE_WINDOWS + 1, dtype=int)
    feature_blocks = []
    for low, high in MULTISCALE_BANDS_HZ:
        sos = butter(
            4,
            (low, high),
            btype="bandpass",
            fs=sampling_rate_hz,
            output="sos",
        )
        filtered = sosfiltfilt(sos, values, axis=-1)
        for start, stop in itertools.pairwise(edges):
            if stop - start < 20:
                raise ValueError("temporal windows must contain at least 20 samples")
            log_variance = np.log(np.var(filtered[:, :, start:stop], axis=-1) + 1e-20)
            feature_blocks.append(log_variance)

            if channel_names is not None:
                indices = {str(name).upper(): i for i, name in enumerate(channel_names)}
                for left, right in (("C3", "C4"), ("FC3", "FC4"), ("CP3", "CP4")):
                    if left in indices and right in indices:
                        feature_blocks.append(
                            (log_variance[:, indices[left]] - log_variance[:, indices[right]])[
                                :, None
                            ]
                        )

    return np.concatenate(feature_blocks, axis=1)


def _subject_roles(groups: np.ndarray):
    """Yield fit, model-selection, calibration and test masks with disjoint people."""

    subjects = sorted(int(value) for value in np.unique(groups))
    if len(subjects) < 8:
        raise ValueError(
            "Hierarchical EEG evaluation requires at least eight participants "
            "for fitting, model selection, calibration and independent testing"
        )
    for index, held_out in enumerate(subjects):
        selection_ids = {
            subjects[(index + 1) % len(subjects)],
            subjects[(index + 2) % len(subjects)],
        }
        calibration_ids = {
            subjects[(index + 3) % len(subjects)],
            subjects[(index + 4) % len(subjects)],
        }
        fit_ids = set(subjects) - selection_ids - calibration_ids - {held_out}
        masks = (
            np.isin(groups, list(fit_ids)),
            np.isin(groups, list(selection_ids)),
            np.isin(groups, list(calibration_ids)),
            groups == held_out,
        )
        if not np.all(np.sum(np.stack(masks).astype(int), axis=0) == 1):
            raise AssertionError("Participant roles must partition every trial exactly once")
        yield (
            masks,
            held_out,
            tuple(sorted(selection_ids)),
            tuple(sorted(calibration_ids)),
            tuple(sorted(fit_ids)),
        )


def _select_model(
    factories,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    validation_groups: np.ndarray,
    balanced_accuracy_score,
) -> tuple[str, float]:
    validation_subjects = np.unique(validation_groups)
    results = []
    for name, factory in factories.items():
        model = factory()
        model.fit(x_fit, y_fit)
        predicted = model.predict(x_validation)
        participant_scores = []
        for subject in validation_subjects:
            mask = validation_groups == subject
            if len(np.unique(y_validation[mask])) < 2:
                raise ValueError(
                    f"Model-selection participant {subject} is missing a required class"
                )
            participant_scores.append(
                float(balanced_accuracy_score(y_validation[mask], predicted[mask]))
            )
        results.append((float(np.mean(participant_scores)), name))
    score, name = max(results, key=lambda item: (item[0], item[1]))
    return name, score


def _class_probability(model, x: np.ndarray, label: int) -> np.ndarray:
    classes = [int(value) for value in model.classes_]
    if label not in classes:
        raise ValueError(f"Fitted EEG model does not contain class {label}")
    return model.predict_proba(x)[:, classes.index(label)]


def select_motion_threshold(
    truths: np.ndarray,
    motion_probabilities: np.ndarray,
    groups: np.ndarray,
    maximum_false_motion_rate: float = DEFAULT_FALSE_MOTION_LIMIT,
) -> float:
    """Maximise movement recall while meeting the REST false-motion cap for every participant."""

    y = np.asarray(truths, dtype=int)
    probability = np.asarray(motion_probabilities, dtype=float)
    group_ids = np.asarray(groups)
    if y.ndim != 1 or probability.shape != y.shape or group_ids.shape != y.shape or not len(y):
        raise ValueError("truths, probabilities and groups must be non-empty aligned vectors")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("motion probabilities must be finite values in [0, 1]")
    if not 0 <= maximum_false_motion_rate <= 1:
        raise ValueError("maximum_false_motion_rate must be in [0, 1]")
    if not np.any(y == 0) or not np.any(y != 0):
        raise ValueError("calibration data must contain REST and movement trials")

    candidates = []
    for threshold in THRESHOLD_GRID:
        accepted = probability >= threshold
        false_rates, recalls = [], []
        for subject in np.unique(group_ids):
            mask = group_ids == subject
            rest = mask & (y == 0)
            motion = mask & (y != 0)
            if not np.any(rest) or not np.any(motion):
                raise ValueError("each calibration participant must contain REST and movement")
            false_rates.append(float(np.mean(accepted[rest])))
            recalls.append(float(np.mean(accepted[motion])))
        if not false_rates or not recalls:
            raise ValueError("each calibration participant must contain REST and movement")
        worst_false_rate = float(max(false_rates))
        recall = float(np.mean(recalls))
        if worst_false_rate <= maximum_false_motion_rate:
            candidates.append((recall, -worst_false_rate, threshold))
    return float(max(candidates)[2]) if candidates else 1.01


def select_direction_threshold(
    truths: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    maximum_wrong_direction_rate: float = DEFAULT_WRONG_DIRECTION_LIMIT,
) -> float:
    """Maximise direction coverage while meeting each participant's accepted-error limit."""

    y = np.asarray(truths, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    group_ids = np.asarray(groups)
    if scores.ndim != 2 or scores.shape[1] != 2 or scores.shape[0] != len(y):
        raise ValueError("direction probabilities must have shape (trials, 2)")
    if group_ids.shape != y.shape or not len(y):
        raise ValueError("truths and groups must be non-empty and aligned")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("direction probabilities must be finite values in [0, 1]")
    if not np.allclose(scores.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("each direction probability row must sum to 1")
    if not 0 <= maximum_wrong_direction_rate <= 1:
        raise ValueError("maximum_wrong_direction_rate must be in [0, 1]")
    if set(np.unique(y)) != {1, 2}:
        raise ValueError("direction calibration requires both LEFT and RIGHT trials")
    for subject in np.unique(group_ids):
        if set(np.unique(y[group_ids == subject])) != {1, 2}:
            raise ValueError(
                f"direction calibration participant {subject} must contain LEFT and RIGHT"
            )

    predicted = np.where(scores[:, 0] >= scores[:, 1], 1, 2)
    confidence = scores.max(axis=1)
    candidates = []
    for threshold in THRESHOLD_GRID:
        accepted = confidence >= threshold
        coverages, wrong_rates, accuracies = [], [], []
        for subject in np.unique(group_ids):
            mask = group_ids == subject
            coverages.append(float(np.mean(accepted[mask])))
            selected = mask & accepted
            if np.any(selected):
                wrong_rates.append(float(np.mean(predicted[selected] != y[selected])))
                accuracies.append(float(np.mean(predicted[selected] == y[selected])))
        coverage = float(np.mean(coverages))
        worst_wrong_rate = float(max(wrong_rates)) if wrong_rates else 0.0
        accuracy = float(np.mean(accuracies)) if accuracies else 0.0
        if worst_wrong_rate <= maximum_wrong_direction_rate:
            candidates.append((coverage, accuracy, -worst_wrong_rate, threshold))
    return float(max(candidates)[3]) if candidates else 1.01


def select_single_stage_threshold(
    truths: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray | None = None,
    maximum_false_motion_rate: float = DEFAULT_FALSE_MOTION_LIMIT,
) -> float:
    """Calibrate the single-stage reference under the same false-motion budget."""

    y = np.asarray(truths, dtype=int)
    scores = np.asarray(probabilities, dtype=float)
    if scores.shape != (len(y), 3) or not len(y):
        raise ValueError("single-stage probabilities must have shape (trials, 3)")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("class probabilities must be finite values in [0, 1]")
    if not np.allclose(scores.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("class probability rows must sum to 1")
    group_ids = np.zeros(len(y), dtype=int) if groups is None else np.asarray(groups)
    if group_ids.shape != y.shape:
        raise ValueError("groups must align with single-stage truths")
    if not 0 <= maximum_false_motion_rate <= 1:
        raise ValueError("maximum_false_motion_rate must be in [0, 1]")

    raw = scores.argmax(axis=1)
    confidence = scores.max(axis=1)
    candidates = []
    for threshold in THRESHOLD_GRID:
        actions = np.where((raw != 0) & (confidence >= threshold), raw, 0)
        false_rates, correct_rates, wrong_rates = [], [], []
        for subject in np.unique(group_ids):
            mask = group_ids == subject
            rest = mask & (y == 0)
            motion = mask & (y != 0)
            if not np.any(rest) or not np.any(motion):
                raise ValueError("each calibration participant must contain REST and movement")
            false_rates.append(float(np.mean(actions[rest] != 0)))
            correct_rates.append(float(np.mean(actions[motion] == y[motion])))
            wrong_rates.append(
                float(np.mean((actions[motion] != 0) & (actions[motion] != y[motion])))
            )
        worst_false_rate = float(max(false_rates))
        correct_motion = float(np.mean(correct_rates))
        wrong_direction = float(np.mean(wrong_rates))
        if worst_false_rate <= maximum_false_motion_rate:
            candidates.append((correct_motion, -wrong_direction, -worst_false_rate, threshold))
    return float(max(candidates)[3]) if candidates else 1.01


def _actions_metrics(y, actions, probabilities, deps, class_names):
    accepted = actions != 0
    movement = y != 0
    accepted_movement = accepted & movement
    correct = accepted_movement & (actions == y)
    wrong = accepted_movement & (actions != y)
    raw = np.asarray(probabilities).argmax(axis=1)
    probability_rows = [
        {name: float(row[index]) for index, name in enumerate(class_names)}
        for row in probabilities
    ]
    return {
        "balanced_accuracy": float(deps["balanced_accuracy_score"](y, actions)),
        "macro_f1": float(
            deps["f1_score"](y, actions, labels=[0, 1, 2], average="macro", zero_division=0)
        ),
        "rest_false_motion": float(np.mean(accepted[y == 0])),
        "motion_correct": float(np.mean(actions[movement] == y[movement])),
        "motion_wrong_direction": float(np.mean(wrong[movement])),
        "motion_held": float(np.mean(actions[movement] == 0)),
        "motion_coverage": float(np.mean(accepted[movement])),
        "accepted_direction_accuracy": (
            float(np.mean(correct[accepted_movement])) if np.any(accepted_movement) else 0.0
        ),
        "accepted_wrong_direction_rate": (
            float(np.mean(wrong[accepted_movement])) if np.any(accepted_movement) else 0.0
        ),
        "ece": expected_calibration_error(
            np.max(probabilities, axis=1).tolist(), (raw == y).tolist()
        ),
        "brier_score": multiclass_brier_score(
            probability_rows, [class_names[int(value)] for value in y], class_names
        ),
        "confusion_matrix": deps["confusion_matrix"](y, actions, labels=[0, 1, 2]).tolist(),
    }


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty EEG benchmark table")
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _origin_fields(origin: object) -> dict[str, object]:
    if isinstance(origin, Mapping):
        return dict(origin)
    if isinstance(origin, (tuple, list)) and len(origin) >= 2:
        return {"run": origin[0], "start_sample": origin[1]}
    return {"trial_origin": str(origin)}


def run_hierarchical_benchmark(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    origins: Sequence[object],
    output_dir: str | Path,
    *,
    dataset: str,
    task: str,
    class_names: Sequence[str] = ("REST", "LEFT", "RIGHT"),
    feature_profile: str = "multiscale_motor_cortex_logvariance_v1",
    maximum_false_motion_rate: float = DEFAULT_FALSE_MOTION_LIMIT,
    maximum_wrong_direction_rate: float = DEFAULT_WRONG_DIRECTION_LIMIT,
    rest_baseline_trials: int = 0,
) -> dict[str, object]:
    """Train, select, calibrate and test a two-stage decoder on disjoint participants.

    When rest_baseline_trials is non-zero, each participant supplies a separate neutral REST
    calibration block. Those samples are excluded from model fitting and reported evaluation.
    """

    deps = _dependencies()
    x = np.asarray(features, dtype=float)
    y = np.asarray(labels, dtype=int)
    subject_groups = np.asarray(groups, dtype=int)
    if rest_baseline_trials < 0:
        raise ValueError("rest_baseline_trials cannot be negative")
    baseline_metadata: dict[str, object] = {
        "method": "none",
        "rest_trials_per_subject": 0,
        "calibration_trials_excluded": 0,
        "scored_trials": len(y),
    }
    if rest_baseline_trials:
        x, evaluation_mask, baseline_metadata = normalize_subjects_with_rest_baseline(
            x,
            y,
            subject_groups,
            origins,
            rest_trials_per_subject=rest_baseline_trials,
        )
        x = x[evaluation_mask]
        y = y[evaluation_mask]
        subject_groups = subject_groups[evaluation_mask]
        origins = [origin for index, origin in enumerate(origins) if evaluation_mask[index]]
        feature_profile = f"{feature_profile} + REST-baseline-calibrated"
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("features must be a finite two-dimensional matrix")
    if y.shape != (len(x),) or subject_groups.shape != y.shape or len(origins) != len(y):
        raise ValueError("features, labels, groups and origins must have equal trial counts")
    quality_flags = quality_flags_from_origins(origins)
    x = x.copy()
    x[~quality_flags] = 0.0
    if not np.isfinite(x).all():
        raise ValueError("quality-approved features must contain only finite values")
    if set(np.unique(y)) != set(CLASSES):
        raise ValueError("the hierarchical decoder requires labels 0=REST, 1=LEFT, 2=RIGHT")
    if len(class_names) != 3:
        raise ValueError("class_names must contain REST, LEFT and RIGHT labels")
    if not 0 <= maximum_false_motion_rate <= 1:
        raise ValueError("maximum_false_motion_rate must be in [0, 1]")
    if not 0 <= maximum_wrong_direction_rate <= 1:
        raise ValueError("maximum_wrong_direction_rate must be in [0, 1]")
    for subject in np.unique(subject_groups):
        if set(np.unique(y[subject_groups == subject])) != set(CLASSES):
            raise ValueError(f"participant {subject} must contain REST, LEFT and RIGHT")

    factories = deps["factories"]
    participant_rows = []
    prediction_rows = []
    all_confusions = {"single_stage": np.zeros((3, 3), dtype=int), "hierarchical": np.zeros((3, 3), dtype=int)}
    selected_counts = {
        "single_stage": Counter(),
        "motion": Counter(),
        "direction": Counter(),
    }
    selected_scores = defaultdict(list)
    decision_reason_counts = Counter()

    for masks, held_out, selection_ids, calibration_ids, fit_ids in _subject_roles(subject_groups):
        fit_mask, selection_mask, calibration_mask, test_mask = masks
        fit_mask = fit_mask & quality_flags
        selection_mask = selection_mask & quality_flags
        calibration_mask = calibration_mask & quality_flags
        x_fit, y_fit = x[fit_mask], y[fit_mask]
        x_selection, y_selection = x[selection_mask], y[selection_mask]
        x_calibration, y_calibration = x[calibration_mask], y[calibration_mask]
        x_test, y_test = x[test_mask], y[test_mask]
        if set(np.unique(y_fit)) != set(CLASSES):
            raise ValueError(f"fit participants lack a class in fold {held_out}")
        if set(np.unique(y_selection)) != set(CLASSES):
            raise ValueError(f"model-selection participants lack a class in fold {held_out}")
        if set(np.unique(y_calibration)) != set(CLASSES):
            raise ValueError(f"calibration participants lack a class in fold {held_out}")

        single_name, single_score = _select_model(
            factories, x_fit, y_fit, x_selection, y_selection,
            subject_groups[selection_mask], deps["balanced_accuracy_score"]
        )
        motion_name, motion_score = _select_model(
            factories, x_fit, (y_fit != 0).astype(int), x_selection,
            (y_selection != 0).astype(int), subject_groups[selection_mask],
            deps["balanced_accuracy_score"]
        )
        fit_motion = y_fit != 0
        select_motion = y_selection != 0
        direction_name, direction_score = _select_model(
            factories, x_fit[fit_motion], y_fit[fit_motion],
            x_selection[select_motion], y_selection[select_motion],
            subject_groups[selection_mask][select_motion],
            deps["balanced_accuracy_score"]
        )

        single_model = factories[single_name]().fit(x_fit, y_fit)
        motion_model = factories[motion_name]().fit(x_fit, (y_fit != 0).astype(int))
        direction_model = factories[direction_name]().fit(
            x_fit[fit_motion], y_fit[fit_motion]
        )

        calibration_single = single_model.predict_proba(x_calibration)
        calibration_motion = _class_probability(motion_model, x_calibration, 1)
        calibration_direction_mask = y_calibration != 0
        calibration_direction = direction_model.predict_proba(
            x_calibration[calibration_direction_mask]
        )
        calibration_direction_classes = [int(value) for value in direction_model.classes_]
        calibration_direction = calibration_direction[
            :, [calibration_direction_classes.index(1), calibration_direction_classes.index(2)]
        ]
        motion_threshold = select_motion_threshold(
            y_calibration,
            calibration_motion,
            subject_groups[calibration_mask],
            maximum_false_motion_rate,
        )
        direction_threshold = select_direction_threshold(
            y_calibration[calibration_direction_mask],
            calibration_direction,
            subject_groups[calibration_mask][calibration_direction_mask],
            maximum_wrong_direction_rate,
        )
        single_threshold = select_single_stage_threshold(
            y_calibration,
            calibration_single,
            subject_groups[calibration_mask],
            maximum_false_motion_rate,
        )

        test_single = single_model.predict_proba(x_test)
        single_raw = test_single.argmax(axis=1)
        single_confidence = test_single.max(axis=1)
        single_actions = np.where(
            (single_raw != 0) & (single_confidence >= single_threshold), single_raw, 0
        )

        test_motion_probability = _class_probability(motion_model, x_test, 1)
        test_direction = direction_model.predict_proba(x_test)
        direction_classes = [int(value) for value in direction_model.classes_]
        test_direction = test_direction[
            :, [direction_classes.index(1), direction_classes.index(2)]
        ]
        direction_prediction = np.where(
            test_direction[:, 0] >= test_direction[:, 1], 1, 2
        )
        direction_confidence = test_direction.max(axis=1)
        test_source_indices = np.flatnonzero(test_mask)
        test_quality = [
            bool(_origin_fields(origins[int(source_index)]).get("signal_quality_ok", True))
            for source_index in test_source_indices
        ]
        # Both policies must abstain on the same independently rejected windows.
        single_actions[~np.asarray(test_quality, dtype=bool)] = 0
        decisions = [
            decide_hierarchical_intent(
                float(test_motion_probability[position]),
                test_direction[position],
                motion_threshold=motion_threshold,
                direction_threshold=direction_threshold,
                signal_quality_ok=test_quality[position],
            )
            for position in range(len(y_test))
        ]
        hierarchical_actions = np.asarray(
            [
                0 if decision.action == "HOLD" else 1 if decision.action == "LEFT" else 2
                for decision in decisions
            ],
            dtype=int,
        )
        decision_reason_counts.update(decision.reason for decision in decisions)

        hierarchical_probabilities = np.column_stack(
            (
                1.0 - test_motion_probability,
                test_motion_probability * test_direction[:, 0],
                test_motion_probability * test_direction[:, 1],
            )
        )
        single_metrics = _actions_metrics(
            y_test, single_actions, test_single, deps, class_names
        )
        hierarchical_metrics = _actions_metrics(
            y_test, hierarchical_actions, hierarchical_probabilities, deps, class_names
        )
        motion_truth = (y_test != 0).astype(int)
        motion_prediction = (test_motion_probability >= motion_threshold).astype(int)
        direction_test_mask = y_test != 0
        direction_balanced = float(
            deps["balanced_accuracy_score"](
                y_test[direction_test_mask],
                direction_prediction[direction_test_mask],
            )
        )

        participant_rows.append(
            {
                "held_out_subject": held_out,
                "fit_subjects": ";".join(map(str, fit_ids)),
                "model_selection_subjects": ";".join(map(str, selection_ids)),
                "calibration_subjects": ";".join(map(str, calibration_ids)),
                "single_stage_model": single_name,
                "motion_model": motion_name,
                "direction_model": direction_name,
                "single_stage_validation_balanced_accuracy": single_score,
                "motion_validation_balanced_accuracy": motion_score,
                "direction_validation_balanced_accuracy": direction_score,
                "single_stage_threshold": single_threshold,
                "motion_threshold": motion_threshold,
                "direction_threshold": direction_threshold,
                "motion_detector_balanced_accuracy": float(
                    deps["balanced_accuracy_score"](motion_truth, motion_prediction)
                ),
                "direction_decoder_balanced_accuracy": direction_balanced,
                **{
                    f"single_{key}": value
                    for key, value in single_metrics.items()
                    if key != "confusion_matrix"
                },
                **{
                    f"hierarchical_{key}": value
                    for key, value in hierarchical_metrics.items()
                    if key != "confusion_matrix"
                },
            }
        )
        all_confusions["single_stage"] += np.asarray(single_metrics["confusion_matrix"])
        all_confusions["hierarchical"] += np.asarray(hierarchical_metrics["confusion_matrix"])
        for key, name, score in (
            ("single_stage", single_name, single_score),
            ("motion", motion_name, motion_score),
            ("direction", direction_name, direction_score),
        ):
            selected_counts[key][name] += 1
            selected_scores[(key, name)].append(score)

        for position, source_index in enumerate(test_source_indices):
            prediction_rows.append(
                {
                    **_origin_fields(origins[source_index]),
                    "held_out_subject": held_out,
                    "truth": class_names[int(y_test[position])],
                    "single_stage_raw": class_names[int(single_raw[position])],
                    "single_stage_action": class_names[int(single_actions[position])],
                    "hierarchical_action": class_names[int(hierarchical_actions[position])],
                    "decision_reason": decisions[position].reason,
                    "rest_probability": float(hierarchical_probabilities[position, 0]),
                    "motion_probability": float(test_motion_probability[position]),
                    "left_probability": float(hierarchical_probabilities[position, 1]),
                    "right_probability": float(hierarchical_probabilities[position, 2]),
                    "direction_confidence": float(direction_confidence[position]),
                    "single_stage_threshold": single_threshold,
                    "motion_threshold": motion_threshold,
                    "direction_threshold": direction_threshold,
                }
            )

    def winning_model(role: str) -> str:
        candidates = list(selected_counts[role])
        if not candidates:
            raise RuntimeError(f"No selected models were recorded for {role}")
        return max(
            candidates,
            key=lambda name: (
                selected_counts[role][name],
                float(np.mean(selected_scores[(role, name)])),
                name,
            ),
        )

    final_single_name = winning_model("single_stage")
    final_motion_name = winning_model("motion")
    final_direction_name = winning_model("direction")
    # The exported research models follow the same quality policy as every fold.
    final_x, final_y = x[quality_flags], y[quality_flags]
    final_single = factories[final_single_name]().fit(final_x, final_y)
    final_motion = factories[final_motion_name]().fit(final_x, (final_y != 0).astype(int))
    final_direction = factories[final_direction_name]().fit(
        final_x[final_y != 0], final_y[final_y != 0]
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    participants_path = output / "participant_results.csv"
    predictions_path = output / "predictions.csv"
    summary_path = output / "summary.json"
    model_path = output / "hierarchical_eeg_decoder.joblib"
    _write_rows(participants_path, participant_rows)
    _write_rows(predictions_path, prediction_rows)
    deps["joblib"].dump(
        {
            "dataset": dataset,
            "task": task,
            "subjects": sorted(int(value) for value in np.unique(subject_groups)),
            "classes": {index: name for index, name in enumerate(class_names)},
            "feature_profile": feature_profile,
            "feature_count": int(x.shape[1]),
            "bands_hz": MULTISCALE_BANDS_HZ,
            "temporal_windows": MULTISCALE_WINDOWS,
            "single_stage_pipeline": final_single,
            "motion_pipeline": final_motion,
            "direction_pipeline": final_direction,
            "selected_models": {
                "single_stage": final_single_name,
                "motion": final_motion_name,
                "direction": final_direction_name,
            },
            "thresholds": None,
            "fit_quality_approved_trials": int(len(final_y)),
            "rest_baseline_calibration": {
                "method": baseline_metadata["method"],
                "rest_trials_per_subject": rest_baseline_trials,
                "online_adapter_defaults": {
                    "learning_rate": 0.05,
                    "maximum_step_scale": 0.25,
                    "scale_floor": 0.05,
                    "maximum_sample_drift": 8.0,
                    "maximum_baseline_shift": 3.0,
                },
                "online_update_policy": (
                    "Update only from externally confirmed REST periods with independent signal "
                    "quality approval; freeze and request recalibration after extreme drift."
                ),
            },
            "deployment_status": (
                "Research artifact only. Recalibrate both stages on independent participants "
                "before any online or physical-robot use."
            ),
        },
        model_path,
    )

    quality_summary = {
        "accepted_trials": int(np.sum(quality_flags)),
        "rejected_trials": int(np.sum(~quality_flags)),
        "rejected_by_participant": {
            str(subject): int(
                np.sum((subject_groups == subject) & ~quality_flags)
            )
            for subject in sorted(int(value) for value in np.unique(subject_groups))
        },
    }

    metric_names = (
        "balanced_accuracy",
        "macro_f1",
        "rest_false_motion",
        "motion_correct",
        "motion_wrong_direction",
        "motion_held",
        "motion_coverage",
        "accepted_direction_accuracy",
        "accepted_wrong_direction_rate",
        "ece",
        "brier_score",
    )
    comparison = {}
    for policy in ("single", "hierarchical"):
        comparison[policy] = {
            metric: {
                "mean": float(np.mean([row[f"{policy}_{metric}"] for row in participant_rows])),
                "std": float(np.std([row[f"{policy}_{metric}"] for row in participant_rows], ddof=1)),
            }
            for metric in metric_names
        }
        comparison[policy]["worst_participant_risk"] = {
            "rest_false_motion": max(
                row[f"{policy}_rest_false_motion"] for row in participant_rows
            ),
            "accepted_wrong_direction_rate": max(
                row[f"{policy}_accepted_wrong_direction_rate"] for row in participant_rows
            ),
            "minimum_motion_coverage": min(
                row[f"{policy}_motion_coverage"] for row in participant_rows
            ),
        }

    summary = {
        "dataset": dataset,
        "task": task,
        "subjects": sorted(int(value) for value in np.unique(subject_groups)),
        "trials": len(y),
        "class_counts": {
            class_names[index]: int(np.sum(y == index)) for index in CLASSES
        },
        "evaluation": (
            "Leave-one-participant-out outer test; two model-selection participants; "
            "two separate threshold-calibration participants per fold"
        ),
        "feature_profile": feature_profile,
        "feature_count": int(x.shape[1]),
        "personalization": baseline_metadata,
        "bands_hz": MULTISCALE_BANDS_HZ,
        "temporal_windows": MULTISCALE_WINDOWS,
        "signal_quality": quality_summary,
        "online_drift_adapter": {
            "learning_rate": 0.05,
            "maximum_step_scale": 0.25,
            "scale_floor": 0.05,
            "maximum_sample_drift": 8.0,
            "maximum_baseline_shift": 3.0,
        },
        "signal_quality_screen": {
            "method": "per-window peak-to-peak and flatline channel fraction",
            "maximum_peak_to_peak_uv": 250.0,
            "minimum_peak_to_peak_uv": 0.5,
            "maximum_bad_channel_fraction": 0.25,
            "scope": "gross amplitude/flatline screening only; not full artifact rejection",
        },
        "calibration_constraints": {
            "maximum_false_motion_rate": maximum_false_motion_rate,
            "maximum_wrong_direction_rate": maximum_wrong_direction_rate,
        },
        "selected_model_counts": {
            role: dict(counts) for role, counts in selected_counts.items()
        },
        "final_artifact_models": {
            "single_stage": final_single_name,
            "motion": final_motion_name,
            "direction": final_direction_name,
        },
        "comparison": comparison,
        "decision_reason_counts": dict(decision_reason_counts),
        "confusion_matrices": {
            key: value.tolist() for key, value in all_confusions.items()
        },
        "participant_results_csv": str(participants_path),
        "predictions_csv": str(predictions_path),
        "model_path": str(model_path),
        "summary_json": str(summary_path),
        "scientific_boundary": (
            "Offline cue-aligned EEG benchmark. Cross-participant results do not establish "
            "continuous intent decoding, online performance, or physical-robot safety."
        ),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_physionet_hierarchical_benchmark(
    subjects: Iterable[int],
    task: str = "steering",
    data_dir: str | Path = ".cache/mne",
    output_dir: str | Path = "artifacts/physionet_hierarchical",
    maximum_false_motion_rate: float = DEFAULT_FALSE_MOTION_LIMIT,
    maximum_wrong_direction_rate: float = DEFAULT_WRONG_DIRECTION_LIMIT,
    rest_baseline_trials: int = 0,
) -> dict[str, object]:
    if task not in TASKS:
        raise ValueError(f"Unsupported PhysioNet task: {task}")
    subject_ids = sorted({int(value) for value in subjects})
    if len(subject_ids) < 8:
        raise ValueError("PhysioNet hierarchical evaluation requires at least eight participants")
    if any(value < 1 or value > 109 for value in subject_ids):
        raise ValueError("PhysioNet participant IDs must be between 1 and 109")
    features, labels, groups, origins = load_multiscale_command_features(
        subject_ids, TASKS[task], Path(data_dir)
    )
    return run_hierarchical_benchmark(
        features,
        labels,
        groups,
        origins,
        output_dir,
        dataset="PhysioNet EEG Motor Movement/Imagery Database v1.0.0",
        task=task,
        class_names=TASKS[task].replay,
        feature_profile="continuous-run motor-cortex multiscale log-variance v1",
        maximum_false_motion_rate=maximum_false_motion_rate,
        maximum_wrong_direction_rate=maximum_wrong_direction_rate,
        rest_baseline_trials=rest_baseline_trials,
    )


def run_milimbeeg_hierarchical_benchmark(
    subjects: Iterable[int],
    data_dir: str | Path = ".cache/milimbeeg",
    output_dir: str | Path = "artifacts/milimbeeg_hierarchical",
    maximum_false_motion_rate: float = DEFAULT_FALSE_MOTION_LIMIT,
    maximum_wrong_direction_rate: float = DEFAULT_WRONG_DIRECTION_LIMIT,
    rest_baseline_trials: int = 0,
) -> dict[str, object]:
    from .milimbeeg_dataset import HAND_CLASS_NAMES, load_milimbeeg_hand_epochs

    subject_ids = sorted({int(value) for value in subjects})
    if len(subject_ids) < 8:
        raise ValueError("MILimbEEG hierarchical evaluation requires at least eight participants")
    if any(value < 1 or value > 60 for value in subject_ids):
        raise ValueError("MILimbEEG participant IDs must be between 1 and 60")
    epochs, labels, groups, origins = load_milimbeeg_hand_epochs(subject_ids, data_dir)
    quality_records = [
        assess_eeg_window_quality(epoch)
        for epoch in epochs
    ]
    origins = [
        {**origin, **quality}
        for origin, quality in zip(origins, quality_records, strict=True)
    ]
    safe_epochs = np.nan_to_num(epochs, nan=0.0, posinf=0.0, neginf=0.0)
    for index, quality in enumerate(quality_records):
        if not quality["signal_quality_ok"]:
            safe_epochs[index] = 0.0
    features = extract_multiscale_epoch_features(safe_epochs, 125.0)
    return run_hierarchical_benchmark(
        features,
        labels,
        groups,
        origins,
        output_dir,
        dataset="MILimbEEG / NEMAR nm000328",
        task="rest versus left-hand and right-hand closing",
        class_names=("HOLD", HAND_CLASS_NAMES[1], HAND_CLASS_NAMES[2]),
        feature_profile="8-13/13-30 Hz three-window log-variance v1",
        maximum_false_motion_rate=maximum_false_motion_rate,
        maximum_wrong_direction_rate=maximum_wrong_direction_rate,
        rest_baseline_trials=rest_baseline_trials,
    )
