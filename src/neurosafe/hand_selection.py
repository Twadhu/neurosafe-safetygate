"""Participant-disjoint left/right hand selection benchmark for BCI Competition IV-2a."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np

BCI_IV_2A_EVENT_CODES = {
    769: "LEFT_HAND",
    770: "RIGHT_HAND",
    771: "FEET",
    772: "TONGUE",
    1023: "REJECTED_TRIAL",
}


def _numeric_event_code(description: str) -> int | None:
    match = re.search(r"(?<!\d)(769|770|771|772|1023)(?!\d)", str(description))
    return None if match is None else int(match.group(1))


def event_id_by_dataset_code(event_id: dict[str, int]) -> dict[int, int]:
    """Translate MNE annotation descriptions back to original GDF event codes."""
    mapping: dict[int, int] = {}
    for description, mne_code in event_id.items():
        dataset_code = _numeric_event_code(description)
        if dataset_code in BCI_IV_2A_EVENT_CODES:
            mapping[dataset_code] = int(mne_code)
    return mapping


def select_hand_events(
    events: np.ndarray,
    event_id: dict[str, int],
    sampling_rate_hz: float = 250.0,
    exclude_rejected_trials: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Keep left/right cue events and remove trials marked with event 1023.

    In the standard 2a protocol the cue follows trial start by about two
    seconds and the imagery trial lasts about six seconds. A rejected-trial
    marker inside that interval excludes the corresponding hand cue.
    """
    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive")
    mapping = event_id_by_dataset_code(event_id)
    if 769 not in mapping or 770 not in mapping:
        raise ValueError("GDF annotations must contain both event codes 769 and 770")

    bad_event_id = mapping.get(1023)
    bad_samples = (
        events[events[:, 2] == bad_event_id, 0]
        if exclude_rejected_trials and bad_event_id is not None
        else np.asarray([], dtype=int)
    )
    selected: list[np.ndarray] = []
    labels: list[int] = []
    rejected = 0
    trial_pre_seconds = 2.0
    trial_post_seconds = 4.0

    for row in events:
        if row[2] == mapping[769]:
            label = 0
        elif row[2] == mapping[770]:
            label = 1
        else:
            continue

        cue_sample = int(row[0])
        trial_start = cue_sample - int(round(trial_pre_seconds * sampling_rate_hz))
        trial_end = cue_sample + int(round(trial_post_seconds * sampling_rate_hz))
        if len(bad_samples) and np.any((bad_samples >= trial_start) & (bad_samples <= trial_end)):
            rejected += 1
            continue
        selected.append(row.copy())
        labels.append(label)

    if not selected:
        raise ValueError("No valid left/right hand events remain after event filtering")
    return np.stack(selected), np.asarray(labels, dtype=int), rejected


def discover_bciciv2a_training_files(
    data_dir: str | Path,
    subjects: Iterable[int] = range(1, 10),
) -> list[tuple[int, Path]]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(
            f"BCI IV-2a data folder was not found: {root}. "
            "Download the GDF archive from https://www.bbci.de/competition/iv/download/ "
            "and extract A01T.gdf through A09T.gdf into this folder."
        )
    found: list[tuple[int, Path]] = []
    for subject in sorted({int(value) for value in subjects}):
        if not 1 <= subject <= 9:
            raise ValueError("BCI Competition IV-2a has subjects 1 through 9")
        path = root / f"A{subject:02d}T.gdf"
        if not path.is_file():
            raise FileNotFoundError(f"Missing training-session file: {path}")
        found.append((subject, path))
    return found


def load_bciciv2a_hand_epochs(
    data_dir: str | Path,
    subjects: Iterable[int] = range(1, 10),
    tmin: float = 0.5,
    tmax: float = 2.5,
    l_freq: float = 8.0,
    h_freq: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, object]]]:
    """Load only labelled training GDF files and extract left/right hand epochs."""
    if tmin < 0 or tmax <= tmin:
        raise ValueError("Epoch bounds must satisfy 0 <= tmin < tmax")
    if l_freq <= 0 or h_freq <= l_freq:
        raise ValueError("Filter bounds must satisfy 0 < l_freq < h_freq")

    try:
        import mne
    except ImportError as exc:
        raise RuntimeError("MNE is required. Install it with: pip install -e '.[eeg]'") from exc

    all_x: list[np.ndarray] = []
    all_y: list[np.ndarray] = []
    all_groups: list[np.ndarray] = []
    origins: list[dict[str, object]] = []
    expected_channels: tuple[str, ...] | None = None

    for subject, path in discover_bciciv2a_training_files(data_dir, subjects):
        raw = mne.io.read_raw_gdf(path, preload=True, verbose="ERROR")
        raw.pick(picks="eeg")
        sampling_rate = float(raw.info["sfreq"])
        if not np.isclose(sampling_rate, 250.0):
            raise ValueError(
                f"Expected 250 Hz in {path}, found {sampling_rate:g} Hz"
            )
        channel_names = tuple(raw.ch_names)
        if len(channel_names) != 22:
            raise ValueError(f"Expected 22 EEG channels in {path}, found {len(channel_names)}")
        if expected_channels is None:
            expected_channels = channel_names
        elif channel_names != expected_channels:
            raise ValueError(f"EEG channel order differs for subject {subject}")

        raw.filter(l_freq, h_freq, fir_design="firwin", verbose="ERROR")
        events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
        selected_events, labels, _ = select_hand_events(events, event_id, sampling_rate)
        mapping = event_id_by_dataset_code(event_id)
        epochs = mne.Epochs(
            raw,
            selected_events,
            event_id={
                "LEFT_HAND": mapping[769],
                "RIGHT_HAND": mapping[770],
            },
            tmin=tmin,
            tmax=tmax,
            baseline=None,
            preload=True,
            picks="eeg",
            reject_by_annotation=True,
            verbose="ERROR",
        )
        # MNE may drop epochs overlapping BAD annotations, so derive labels
        # from the retained event IDs rather than using the pre-drop array.
        retained_codes = epochs.events[:, 2]
        y_subject = np.where(retained_codes == mapping[769], 0, 1).astype(int)
        x_subject = epochs.get_data(copy=True)
        if len(y_subject) == 0 or set(y_subject.tolist()) != {0, 1}:
            raise ValueError(
                f"Subject {subject} does not contain both hand classes after epoch rejection"
            )
        if x_subject.shape[1] != 22:
            raise ValueError(f"Expected 22 EEG channels after epoching for subject {subject}")

        all_x.append(x_subject)
        all_y.append(y_subject)
        all_groups.append(np.full(len(y_subject), subject, dtype=int))
        for trial_index, (event, label) in enumerate(zip(epochs.events, y_subject, strict=True)):
            origins.append(
                {
                    "subject": subject,
                    "trial_index": trial_index,
                    "cue_sample": int(event[0]),
                    "true_hand": "LEFT_HAND" if label == 0 else "RIGHT_HAND",
                    "source_file": str(path),
                }
            )

    return (
        np.concatenate(all_x),
        np.concatenate(all_y),
        np.concatenate(all_groups),
        origins,
    )


def run_bciciv2a_hand_selection(
    data_dir: str | Path,
    subjects: Iterable[int] = range(1, 10),
    output_dir: str | Path = "artifacts/bci_iv_2a_hand_selection",
) -> dict[str, object]:
    """Run a leave-one-participant-out hand-selection baseline.

    A separate participant is used for confidence-threshold selection in each
    outer fold. The final held-out participant is never used for fitting or
    threshold selection.
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, balanced_accuracy_score
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise RuntimeError("Scikit-learn is required. Install it with: pip install -e '.[eeg]'") from exc

    from .eeg_pipeline import LogVarianceTransformer
    from .selective import select_confidence_threshold

    x, y, groups, origins = load_bciciv2a_hand_epochs(data_dir, subjects)
    participant_ids = sorted(int(value) for value in np.unique(groups))
    if len(participant_ids) < 4:
        raise ValueError("At least four participants are required for fit/validation/test folds")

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

    participant_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    for index, held_out in enumerate(participant_ids):
        validation_subject = participant_ids[(index + 1) % len(participant_ids)]
        test_mask = groups == held_out
        validation_mask = groups == validation_subject
        train_mask = ~(test_mask | validation_mask)
        if len(np.unique(y[train_mask])) != 2 or len(np.unique(y[validation_mask])) != 2:
            raise ValueError("Fit and validation sets must each contain both hand classes")

        model = new_pipeline().fit(x[train_mask], y[train_mask])
        validation_probabilities = model.predict_proba(x[validation_mask])
        validation_predictions = model.predict(x[validation_mask])
        threshold = select_confidence_threshold(
            validation_probabilities.max(axis=1).tolist(),
            (validation_predictions == y[validation_mask]).tolist(),
        ).threshold

        probabilities = model.predict_proba(x[test_mask])
        predictions = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)
        accepted = confidence >= threshold
        truth = y[test_mask]
        accepted_correct = (predictions == truth)[accepted]
        coverage = float(np.mean(accepted))
        selective_accuracy = (
            float(np.mean(accepted_correct)) if len(accepted_correct) else 0.0
        )
        participant_rows.append(
            {
                "held_out_subject": held_out,
                "validation_subject": validation_subject,
                "train_subjects": ";".join(
                    str(value) for value in participant_ids
                    if value not in {held_out, validation_subject}
                ),
                "trials": int(len(truth)),
                "accuracy": float(accuracy_score(truth, predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
                "confidence_threshold": float(threshold),
                "coverage": coverage,
                "selective_accuracy": selective_accuracy,
                "safe_hold_rate": 1.0 - coverage,
            }
        )

        test_origins = [origin for origin, keep in zip(origins, test_mask, strict=True) if keep]
        for origin, actual, predicted, score, is_accepted in zip(
            test_origins, truth, predictions, confidence, accepted, strict=True
        ):
            prediction_rows.append(
                {
                    **origin,
                    "predicted_hand": "LEFT_HAND" if predicted == 0 else "RIGHT_HAND",
                    "confidence": float(score),
                    "threshold": float(threshold),
                    "decision": "EXECUTE" if is_accepted else "SAFE_HOLD",
                    "correct": bool(actual == predicted),
                }
            )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    participant_path = output / "participant_results.csv"
    prediction_path = output / "predictions.csv"
    summary_path = output / "summary.json"

    with participant_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(participant_rows[0]))
        writer.writeheader()
        writer.writerows(participant_rows)
    with prediction_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)

    payload: dict[str, object] = {
        "dataset": "BCI Competition IV-2a / BNCI 2014-001",
        "task": "left-hand versus right-hand motor imagery",
        "subjects": participant_ids,
        "trials": int(len(y)),
        "evaluation": "leave-one-participant-out; next participant used for validation-only threshold selection",
        "model": "channel-wise log-variance + standardized logistic regression",
        "mean_balanced_accuracy": float(
            np.mean([row["balanced_accuracy"] for row in participant_rows])
        ),
        "std_balanced_accuracy": float(
            np.std([row["balanced_accuracy"] for row in participant_rows], ddof=1)
        ),
        "mean_coverage": float(np.mean([row["coverage"] for row in participant_rows])),
        "mean_selective_accuracy": float(
            np.mean([row["selective_accuracy"] for row in participant_rows])
        ),
        "participant_results_csv": str(participant_path),
        "predictions_csv": str(prediction_path),
    }
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
