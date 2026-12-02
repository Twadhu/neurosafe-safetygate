"""Participant-disjoint bilateral hand-closing baseline for MILimbEEG."""

from __future__ import annotations

import csv
import json
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np

MILIMBEEG_EVENTS = {
    "beo": "BASELINE_EYES_OPEN",
    "clh": "CLOSE_LEFT_HAND",
    "crh": "CLOSE_RIGHT_HAND",
    "dlf": "LEFT_FOOT_DORSIFLEXION",
    "plf": "LEFT_FOOT_PLANTARFLEXION",
    "drf": "RIGHT_FOOT_DORSIFLEXION",
    "prf": "RIGHT_FOOT_PLANTARFLEXION",
    "rest": "REST",
}

HAND_CLASS_CODES = {
    "rest": 0,
    "clh": 1,
    "crh": 2,
}

HAND_CLASS_NAMES = {
    0: "REST",
    1: "CLOSE_LEFT_HAND",
    2: "CLOSE_RIGHT_HAND",
}


def _validated_subjects(
    subjects: Iterable[int],
    minimum: int = 1,
) -> list[int]:
    selected = sorted({int(subject) for subject in subjects})
    if len(selected) < minimum:
        raise ValueError(f"MILimbEEG requires at least {minimum} selected participants")
    if any(subject < 1 or subject > 60 for subject in selected):
        raise ValueError("MILimbEEG subject IDs must be between 1 and 60")
    return selected


def load_milimbeeg_hand_epochs(
    subjects: Iterable[int],
    data_dir: str | Path = ".cache/milimbeeg",
    tmin: float = 0.0,
    tmax: float = 3.992,
    l_freq: float = 8.0,
    h_freq: float = 30.0,
    dataset=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
    """Load MI trials for rest, left-hand closing, and right-hand closing.

    The evaluation processes only the selected participants. The current
    MOABB source adapter may download the complete approximately 0.5 GB source
    archive once and cache it locally. The dataset contains 16 EEG channels
    at 125 Hz and 4-second trials. Imagery recordings only are used.
    """
    if tmin < 0 or tmax <= tmin or tmax > 3.992:
        raise ValueError("Epoch bounds must satisfy 0 <= tmin < tmax <= 3.992 seconds")
    if l_freq <= 0 or h_freq <= l_freq or h_freq >= 62.5:
        raise ValueError("Filter bounds must satisfy 0 < l_freq < h_freq < 62.5 Hz")

    selected_subjects = _validated_subjects(subjects)
    try:
        import mne
    except ImportError as exc:
        raise RuntimeError("MNE is required. Install it with: pip install -e '.[eeg]'") from exc

    if dataset is None:
        try:
            from moabb.datasets import MILimbEEG
        except ImportError as exc:
            raise RuntimeError(
                "MOABB is required for MILimbEEG. Use Python 3.11+ and install "
                "with: pip install -e '.[eeg,datasets]'"
            ) from exc
        dataset = MILimbEEG()

    cache_root = Path(data_dir).resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    # Pin this process to NEMAR so a temporary NEMAR failure does not silently
    # fall back to the upstream whole-dataset archive.
    previous_provider = os.environ.get("MOABB_DOWNLOAD_PROVIDER")
    previous_mne_data = os.environ.get("MNE_DATA")
    os.environ["MOABB_DOWNLOAD_PROVIDER"] = "nemar"
    os.environ["MNE_DATA"] = str(cache_root)
    try:
        recordings = dataset.get_data(
            subjects=selected_subjects,
            cache_config={"path": str(cache_root), "use": False},
        )
    finally:
        if previous_provider is None:
            os.environ.pop("MOABB_DOWNLOAD_PROVIDER", None)
        else:
            os.environ["MOABB_DOWNLOAD_PROVIDER"] = previous_provider
        if previous_mne_data is None:
            os.environ.pop("MNE_DATA", None)
        else:
            os.environ["MNE_DATA"] = previous_mne_data

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    origins: list[dict[str, object]] = []
    expected_channels: tuple[str, ...] | None = None

    for subject in selected_subjects:
        subject_recordings = recordings.get(subject)
        if not subject_recordings:
            raise ValueError(f"MILimbEEG returned no recordings for subject {subject}")

        for session_id, runs in sorted(subject_recordings.items(), key=lambda item: str(item[0])):
            for run_id, raw in sorted(runs.items(), key=lambda item: str(item[0])):
                eeg_raw = raw.copy().pick(picks="eeg")
                sampling_rate = float(eeg_raw.info["sfreq"])
                if not np.isclose(sampling_rate, 125.0):
                    raise ValueError(
                        f"Expected 125 Hz for subject {subject}, found {sampling_rate:g} Hz"
                    )
                channel_names = tuple(eeg_raw.ch_names)
                if len(channel_names) != 16:
                    raise ValueError(
                        f"Expected 16 EEG channels for subject {subject}, found {len(channel_names)}"
                    )
                if expected_channels is None:
                    expected_channels = channel_names
                elif channel_names != expected_channels:
                    raise ValueError(f"EEG channel order differs for subject {subject}")

                eeg_raw.filter(
                    l_freq,
                    h_freq,
                    picks="eeg",
                    fir_design="firwin",
                    skip_by_annotation=("edge",),
                    verbose="ERROR",
                )
                events, event_id = mne.events_from_annotations(eeg_raw, verbose="ERROR")
                normalized_event_id = {
                    str(name).strip().lower(): int(code)
                    for name, code in event_id.items()
                }
                missing = set(HAND_CLASS_CODES) - set(normalized_event_id)
                if missing:
                    raise ValueError(
                        f"Missing MILimbEEG hand events for subject {subject}: "
                        f"{', '.join(sorted(missing))}"
                    )

                selected_event_id = {
                    name: normalized_event_id[name] for name in HAND_CLASS_CODES
                }
                selected_codes = set(selected_event_id.values())
                selected_events = events[np.isin(events[:, 2], list(selected_codes))]
                epochs = mne.Epochs(
                    eeg_raw,
                    selected_events,
                    event_id=selected_event_id,
                    tmin=tmin,
                    tmax=tmax,
                    baseline=None,
                    preload=True,
                    picks="eeg",
                    reject_by_annotation=True,
                    verbose="ERROR",
                )
                if len(epochs) == 0:
                    continue

                code_to_label = {
                    event_code: HAND_CLASS_CODES[name]
                    for name, event_code in selected_event_id.items()
                }
                y_subject = np.asarray(
                    [code_to_label[int(code)] for code in epochs.events[:, 2]],
                    dtype=int,
                )
                x_subject = epochs.get_data(copy=True)
                if x_subject.shape[1] != 16:
                    raise ValueError("Expected 16 EEG channels in the retained epochs")

                all_x.append(x_subject)
                all_y.append(y_subject)
                all_groups.append(np.full(len(y_subject), subject, dtype=int))
                for trial_index, (event, label) in enumerate(
                    zip(epochs.events, y_subject, strict=True)
                ):
                    origins.append(
                        {
                            "subject": subject,
                            "session": str(session_id),
                            "run": str(run_id),
                            "trial_index": trial_index,
                            "event_sample": int(event[0]),
                            "true_intent": HAND_CLASS_NAMES[int(label)],
                        }
                    )

    if not all_x:
        raise ValueError("No MILimbEEG hand or rest epochs were loaded")
    x = np.concatenate(all_x)
    y = np.concatenate(all_y)
    groups = np.concatenate(all_groups)
    if set(np.unique(y).tolist()) != set(HAND_CLASS_NAMES):
        raise ValueError("Loaded MILimbEEG data must contain rest and both hand-closing classes")
    return x, y, groups, origins


def _write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty result table")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_milimbeeg_hand_evaluation(
    subjects: Iterable[int],
    data_dir: str | Path = ".cache/milimbeeg",
    output_dir: str | Path = "artifacts/milimbeeg_hand_control",
) -> dict[str, object]:
    """Evaluate rest/left-close/right-close decoding with held-out participants."""
    try:
        import joblib
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError("EEG dependencies are required. Install with: pip install -e '.[eeg]'") from exc

    from .eeg_pipeline import LogVarianceTransformer, participant_splits
    from .models import Command, Prediction, RobotContext
    from .safety_gate import SafetyGate, SafetyGateConfig
    from .selective import select_confidence_threshold

    subject_ids = _validated_subjects(subjects, minimum=4)
    x, y, groups, origins = load_milimbeeg_hand_epochs(subject_ids, data_dir=data_dir)
    if len(np.unique(groups)) < 4:
        raise ValueError("At least four participants must remain after data loading")

    def new_pipeline():
        return Pipeline(
            [
                ("log_variance", LogVarianceTransformer()),
                ("standardize", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=0.1,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=42,
                    ),
                ),
            ]
        )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    participant_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    all_truth: list[int] = []
    all_predictions: list[int] = []

    for train_indices, test_indices, held_out in participant_splits(groups):
        held_out_position = subject_ids.index(held_out)
        validation_subject = subject_ids[(held_out_position + 1) % len(subject_ids)]
        validation_indices = train_indices[groups[train_indices] == validation_subject]
        fit_indices = train_indices[groups[train_indices] != validation_subject]
        if len(np.unique(y[fit_indices])) != 3 or len(np.unique(y[validation_indices])) < 2:
            raise ValueError(
                f"Insufficient class coverage in fit/validation data for held-out subject {held_out}"
            )

        validation_model = new_pipeline().fit(x[fit_indices], y[fit_indices])
        validation_probabilities = validation_model.predict_proba(x[validation_indices])
        validation_predictions = validation_model.predict(x[validation_indices])
        threshold = select_confidence_threshold(
            validation_probabilities.max(axis=1).tolist(),
            (validation_predictions == y[validation_indices]).tolist(),
        ).threshold

        model = new_pipeline().fit(x[train_indices], y[train_indices])
        probabilities = model.predict_proba(x[test_indices])
        predictions = probabilities.argmax(axis=1).astype(int)
        confidence = probabilities.max(axis=1)
        truth = y[test_indices]
        restrict_threshold = max(0.5, threshold - 0.15)
        gate = SafetyGate(
            SafetyGateConfig(
                execute_threshold=threshold,
                restrict_threshold=restrict_threshold,
                maximum_entropy=0.95,
            )
        )
        command_by_class = {
            0: Command.STOP,
            1: Command.LEFT,
            2: Command.RIGHT,
        }
        safety_results = []
        for probability_row, predicted_class in zip(
            probabilities, predictions, strict=True
        ):
            command = command_by_class[int(predicted_class)]
            prediction = Prediction(
                command=command,
                probabilities={
                    Command.STOP: float(probability_row[0]),
                    Command.LEFT: float(probability_row[1]),
                    Command.RIGHT: float(probability_row[2]),
                },
            )
            safety_results.append(
                gate.evaluate(
                    prediction,
                    RobotContext(now=prediction.created_at),
                )
            )
        accepted = np.asarray(
            [result.output_command != Command.STOP for result in safety_results],
            dtype=bool,
        )
        true_movement = truth != 0
        accepted_true_movement = accepted & true_movement
        wrong_hand = accepted_true_movement & (predictions != truth)
        false_movement = accepted & ~true_movement
        movement_count = int(np.sum(true_movement))
        accepted_movement_count = int(np.sum(accepted_true_movement))

        participant_rows.append(
            {
                "held_out_subject": held_out,
                "validation_subject": validation_subject,
                "model_training_subjects": ";".join(
                    str(subject) for subject in subject_ids if subject != held_out
                ),
                "threshold_fit_subjects": ";".join(
                    str(subject) for subject in subject_ids
                    if subject not in {held_out, validation_subject}
                ),
                "trials": len(truth),
                "accuracy": float(np.mean(predictions == truth)),
                "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
                "macro_f1": float(
                    f1_score(
                        truth,
                        predictions,
                        labels=[0, 1, 2],
                        average="macro",
                        zero_division=0,
                    )
                ),
                "confusion_matrix": json.dumps(
                    confusion_matrix(truth, predictions, labels=[0, 1, 2]).tolist()
                ),
                "confidence_threshold": float(threshold),
                "restrict_threshold": float(restrict_threshold),
                "movement_coverage": (
                    accepted_movement_count / movement_count if movement_count else 0.0
                ),
                "accepted_movement_accuracy": (
                    float(np.mean(predictions[accepted_true_movement] == truth[accepted_true_movement]))
                    if accepted_movement_count
                    else 0.0
                ),
                "false_movement_during_rest_rate": (
                    float(np.sum(false_movement)) / int(np.sum(truth == 0))
                    if np.any(truth == 0)
                    else 0.0
                ),
                "wrong_hand_rate": (
                    float(np.sum(wrong_hand)) / accepted_movement_count
                    if accepted_movement_count
                    else 0.0
                ),
            }
        )

        all_truth.extend(int(value) for value in truth)
        all_predictions.extend(int(value) for value in predictions)
        # Preserve the original trial metadata for this held-out participant.
        test_origins = [origin for origin in origins if origin["subject"] == held_out]
        if len(test_origins) != len(truth):
            raise ValueError(f"Trial provenance mismatch for held-out subject {held_out}")
        for origin, actual, predicted, score, safety in zip(
            test_origins, truth, predictions, confidence, safety_results, strict=True
        ):
            if safety.output_command == Command.LEFT:
                approved_action = "CLOSE_LEFT_HAND"
            elif safety.output_command == Command.RIGHT:
                approved_action = "CLOSE_RIGHT_HAND"
            else:
                approved_action = "HOLD"
            prediction_rows.append(
                {
                    **origin,
                    "predicted_intent": HAND_CLASS_NAMES[int(predicted)],
                    "confidence": float(score),
                    "confidence_threshold": float(threshold),
                    "safety_decision": safety.decision.value,
                    "approved_action": approved_action,
                    "speed_scale": safety.speed_scale,
                    "safety_reasons": ";".join(safety.reasons),
                    "correct": bool(actual == predicted),
                }
            )

    participants_path = output / "participant_results.csv"
    predictions_path = output / "predictions.csv"
    summary_path = output / "summary.json"
    model_path = output / "milimbeeg_hand_intent.joblib"
    _write_rows(participants_path, participant_rows)
    _write_rows(predictions_path, prediction_rows)

    final_model = new_pipeline().fit(x, y)
    joblib.dump(
        {
            "pipeline": final_model,
            "dataset": "MILimbEEG / NEMAR nm000328",
            "subjects": subject_ids,
            "classes": HAND_CLASS_NAMES,
            "band_hz": [8.0, 30.0],
            "epoch_seconds": [0.0, 3.992],
            "model": "8-30 Hz channel-wise log-variance + StandardScaler + logistic regression",
            "artifact_training": "Refit on all selected participants after cross-validation",
            "deployment_status": (
                "Research artifact only; choose a deployment threshold using "
                "independent calibration data before use"
            ),
            "fold_thresholds": {
                str(row["held_out_subject"]): row["confidence_threshold"]
                for row in participant_rows
            },
        },
        model_path,
    )

    balanced_scores = [row["balanced_accuracy"] for row in participant_rows]
    thresholds = [row["confidence_threshold"] for row in participant_rows]
    payload: dict[str, object] = {
        "dataset": "MILimbEEG / NEMAR nm000328",
        "dataset_mode": "motor imagery only",
        "subjects": subject_ids,
        "trials": len(y),
        "classes": HAND_CLASS_NAMES,
        "evaluation": "Leave-one-participant-out with a separate validation participant for threshold selection",
        "model": "8-30 Hz log-variance + StandardScaler + logistic regression",
        "safety_gate": {
            "threshold_policy": (
                "fold-specific validation thresholds; no single deployment threshold is selected"
            ),
            "restrict_threshold_offset": 0.15,
            "maximum_entropy": 0.95,
        },
        "model_artifact_status": (
            "research-only; requires independent calibration before deployment"
        ),
        "fold_thresholds": {
            str(row["held_out_subject"]): row["confidence_threshold"]
            for row in participant_rows
        },
        "fold_validation_subjects": {
            str(row["held_out_subject"]): row["validation_subject"]
            for row in participant_rows
        },
        "mean_balanced_accuracy": float(np.mean(balanced_scores)),
        "mean_macro_f1": float(np.mean([row["macro_f1"] for row in participant_rows])),
        "mean_accuracy": float(np.mean([row["accuracy"] for row in participant_rows])),
        "overall_confusion_matrix": confusion_matrix(
            all_truth, all_predictions, labels=[0, 1, 2]
        ).tolist(),
        "std_balanced_accuracy": float(np.std(balanced_scores, ddof=1)),
        "mean_fold_confidence_threshold": float(np.mean(thresholds)),
        "mean_movement_coverage": float(np.mean([row["movement_coverage"] for row in participant_rows])),
        "mean_false_movement_during_rest_rate": float(
            np.mean([row["false_movement_during_rest_rate"] for row in participant_rows])
        ),
        "mean_wrong_hand_rate": float(np.mean([row["wrong_hand_rate"] for row in participant_rows])),
        "participant_results_csv": str(participants_path),
        "predictions_csv": str(predictions_path),
        "model_path": str(model_path),
        "summary_json": str(summary_path),
    }
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
