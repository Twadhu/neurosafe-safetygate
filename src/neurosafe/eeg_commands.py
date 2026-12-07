"""Offline, cue-aligned EEG command benchmarks; no robot-control interface."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .eeg_adaptation import assess_eeg_window_quality


@dataclass(frozen=True)
class Task:
    runs: tuple[int, int, int]
    cues: tuple[str, str, str]
    replay: tuple[str, str, str]


# The same annotation code means different things in the two protocols.
TASKS = {
    "steering": Task((4, 8, 12), ("REST", "LEFT_FIST", "RIGHT_FIST"), ("HOLD", "LEFT", "RIGHT")),
    "longitudinal": Task(
        (6, 10, 14), ("REST", "BOTH_FISTS", "BOTH_FEET"), ("HOLD", "FORWARD", "REVERSE")
    ),
}
REST = 0
CODES = {"T0": 0, "T1": 1, "T2": 2}
BANDS_HZ = ((8, 13), (13, 30))
WINDOW_SECONDS = (1.0, 3.5)  # start inclusive, end exclusive
THRESHOLDS = (*np.linspace(0.0, 1.0, 21).tolist(), 1.01)  # last option abstains on all motion
MULTISCALE_BANDS_HZ = ((8.0, 13.0), (13.0, 30.0))
MULTISCALE_WINDOWS = 3
MOTOR_CHANNELS = (
    "FC3", "FC4", "C3", "C4", "Cz", "CP3", "CP4",
    "FC1", "FC2", "CP1", "CP2", "FCz", "CPz",
)
LATERAL_PAIRS = (("C3", "C4"), ("FC3", "FC4"), ("CP3", "CP4"))


def valid_windows(annotations, sfreq, n_samples):
    """Yield equal windows wholly inside their annotation and before the next cue."""
    start_offset, end_offset = (round(value * sfreq) for value in WINDOW_SECONDS)
    known = [
        (start, duration, CODES[label]) for start, duration, label in annotations if label in CODES
    ]
    for index, (onset, duration, label) in enumerate(known):
        cue_start = round(onset * sfreq)
        start = cue_start + start_offset
        stop = cue_start + end_offset
        next_cue = round(known[index + 1][0] * sfreq) if index + 1 < len(known) else n_samples
        if 0 <= start < stop <= min(round((onset + duration) * sfreq), next_cue, n_samples):
            yield start, stop, label


def load_command_features(subjects, task: Task, data_dir: Path):
    """Extract fixed log-bandpower features independently for each offline epoch."""
    import mne
    from mne.datasets import eegbci
    from scipy.signal import butter, sosfiltfilt

    data_dir.mkdir(parents=True, exist_ok=True)
    features, labels, groups, origins = [], [], [], []
    expected_channels = None
    for subject in subjects:
        files = eegbci.load_data(
            subject, list(task.runs), path=data_dir, update_path=False, verbose=False
        )
        for run, filename in zip(task.runs, files, strict=True):
            raw = mne.io.read_raw_edf(filename, preload=False, verbose=False)
            eegbci.standardize(raw)
            eeg = raw.copy().pick("eeg")
            channel_names = tuple(eeg.ch_names)
            if expected_channels is None:
                expected_channels = channel_names
            if channel_names != expected_channels:
                raise ValueError(f"EEG channel mismatch in participant {subject}, run {run}")
            sfreq = eeg.info["sfreq"]
            samples = eeg.get_data()
            filters = [
                butter(4, band, btype="bandpass", fs=sfreq, output="sos") for band in BANDS_HZ
            ]
            annotations = zip(
                raw.annotations.onset,
                raw.annotations.duration,
                raw.annotations.description,
                strict=True,
            )
            for start, stop, label in valid_windows(annotations, sfreq, eeg.n_times):
                epoch = samples[:, start:stop]
                bands = [
                    np.log(np.var(sosfiltfilt(sos, epoch), axis=-1) + 1e-20) for sos in filters
                ]
                features.append(np.concatenate(bands))
                labels.append(label)
                groups.append(subject)
                origins.append((run, start))
    if not features:
        raise ValueError("No complete 1.0-3.5 s EEG windows were found")
    return np.stack(features), np.asarray(labels), np.asarray(groups), origins


def load_multiscale_command_features(subjects, task: Task, data_dir: Path):
    """Extract multi-band, multi-window motor-cortex features from continuous runs.

    Each run is filtered before cue windows are cut, avoiding the edge artefacts
    caused by filtering every short trial independently. Only motor-relevant
    10-20 channels and left/right hemispheric contrasts are retained.
    """

    import mne
    from mne.datasets import eegbci
    from scipy.signal import butter, sosfiltfilt

    selected_subjects = sorted({int(subject) for subject in subjects})
    if not selected_subjects:
        raise ValueError("At least one EEG participant is required")
    data_dir.mkdir(parents=True, exist_ok=True)
    features, labels, groups, origins = [], [], [], []
    expected_channels = None

    for subject in selected_subjects:
        files = eegbci.load_data(
            subject, list(task.runs), path=data_dir, update_path=False, verbose=False
        )
        for run, filename in zip(task.runs, files, strict=True):
            raw = mne.io.read_raw_edf(filename, preload=False, verbose=False)
            eegbci.standardize(raw)
            eeg = raw.copy().pick("eeg")
            channel_names = tuple(eeg.ch_names)
            if expected_channels is None:
                expected_channels = channel_names
            elif channel_names != expected_channels:
                raise ValueError(f"EEG channel mismatch in participant {subject}, run {run}")

            channel_indices = {name: index for index, name in enumerate(channel_names)}
            selected_names = [name for name in MOTOR_CHANNELS if name in channel_indices]
            if len(selected_names) < 6 or not {"C3", "C4"} <= set(selected_names):
                raise ValueError(
                    f"Participant {subject} is missing required motor-cortex EEG channels"
                )
            selected_indices = [channel_indices[name] for name in selected_names]
            lateral_pairs = [
                (channel_indices[left], channel_indices[right])
                for left, right in LATERAL_PAIRS
                if left in channel_indices and right in channel_indices
            ]

            raw_samples = eeg.get_data()
            samples = np.nan_to_num(raw_samples, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
            filtered_bands = [
                sosfiltfilt(
                    butter(4, band, btype="bandpass", fs=eeg.info["sfreq"], output="sos"),
                    samples,
                    axis=-1,
                )
                for band in MULTISCALE_BANDS_HZ
            ]
            annotations = zip(
                raw.annotations.onset,
                raw.annotations.duration,
                raw.annotations.description,
                strict=True,
            )
            for start, stop, label in valid_windows(annotations, eeg.info["sfreq"], eeg.n_times):
                edges = np.linspace(start, stop, MULTISCALE_WINDOWS + 1, dtype=int)
                vector = []
                for filtered in filtered_bands:
                    for segment_start, segment_stop in itertools.pairwise(edges):
                        segment = filtered[:, segment_start:segment_stop]
                        log_variance = np.log(np.var(segment, axis=-1) + 1e-20)
                        vector.extend(log_variance[selected_indices].tolist())
                        vector.extend(
                            float(log_variance[left] - log_variance[right])
                            for left, right in lateral_pairs
                        )
                features.append(vector)
                labels.append(label)
                groups.append(subject)
                quality = assess_eeg_window_quality(
                    raw_samples[selected_indices, start:stop]
                )
                if not quality["signal_quality_ok"]:
                    vector = [0.0] * len(vector)
                origins.append(
                    {
                        "participant": subject,
                        "run": int(run),
                        "start_sample": int(start),
                        **quality,
                    }
                )

    if not features:
        raise ValueError("No complete multiscale EEG windows were found")
    return (
        np.asarray(features, dtype=float),
        np.asarray(labels, dtype=int),
        np.asarray(groups, dtype=int),
        origins,
    )


def participant_folds(groups):
    """Deterministic, identity-disjoint fit, validation, and test sets."""
    subjects = np.unique(groups)
    if len(subjects) < 4:
        raise ValueError("At least four participants are required")
    n_validation = 2 if len(subjects) >= 5 else 1
    for index, held_out in enumerate(subjects):
        validation_ids = [
            subjects[(index + offset) % len(subjects)] for offset in range(1, n_validation + 1)
        ]
        test = groups == held_out
        validation = np.isin(groups, validation_ids)
        yield ~(test | validation), validation, test


def action_metrics(y, actions):
    """Rates use the denominators stated in the names, not accepted trials only."""
    rest = y == REST
    motion = ~rest
    if not rest.any() or not motion.any():
        raise ValueError("Both REST and motion are required to score commands")
    return {
        "rest_false_motion": float(np.mean(actions[rest] != REST)),
        "motion_correct": float(np.mean(actions[motion] == y[motion])),
        "motion_wrong_direction": float(
            np.mean((actions[motion] != REST) & (actions[motion] != y[motion]))
        ),
        "motion_held": float(np.mean(actions[motion] == REST)),
    }


def gated_actions(probabilities, threshold):
    raw = probabilities.argmax(axis=1)
    return np.where(probabilities.max(axis=1) >= threshold, raw, REST)


def select_threshold(y, probabilities, groups, rest_limit):
    """Pick a validation-only threshold, weighting each validation person equally."""
    masks = [groups == participant for participant in np.unique(groups)]
    candidates = []
    for threshold in THRESHOLDS:
        actions = gated_actions(probabilities, threshold)
        scores = [action_metrics(y[mask], actions[mask]) for mask in masks]
        rest = np.mean([score["rest_false_motion"] for score in scores])
        correct = np.mean([score["motion_correct"] for score in scores])
        wrong = np.mean([score["motion_wrong_direction"] for score in scores])
        if rest <= rest_limit:
            candidates.append((correct, -wrong, -rest, threshold))
    return float(max(candidates)[-1])  # a hold-only fallback always qualifies


def evaluate(x, y, groups, origins, task: Task, rest_limit):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def new_model():
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", C=0.1, max_iter=2000, random_state=42),
        )

    for subject in np.unique(groups):
        if set(y[groups == subject]) != set(CODES.values()):
            raise ValueError(f"Participant {subject} does not have all three cue classes")
    participants, trials = [], []
    confusion = np.zeros((3, 3), dtype=int)
    for fit, val, test in participant_folds(groups):
        model = new_model().fit(x[fit], y[fit])
        motion_fit = fit & (y != REST)
        binary = new_model().fit(x[motion_fit], y[motion_fit])
        threshold = select_threshold(y[val], model.predict_proba(x[val]), groups[val], rest_limit)
        # Do not refit after choosing the threshold: that would change its score scale.
        probabilities = model.predict_proba(x[test])
        raw = probabilities.argmax(axis=1)
        truth = y[test]
        confusion += confusion_matrix(truth, raw, labels=[0, 1, 2])
        outputs = {
            "always_hold": np.zeros_like(truth),
            "forced_binary_motion": binary.predict(x[test]),
            "three_class_argmax": raw,
            "three_class_abstention": gated_actions(probabilities, threshold),
        }
        for policy, actions in outputs.items():
            participants.append(
                {
                    "participant": int(groups[test][0]),
                    "fit_participants": ";".join(map(str, np.unique(groups[fit]))),
                    "validation_participants": ";".join(map(str, np.unique(groups[val]))),
                    "policy": policy,
                    "trials": int(test.sum()),
                    "rest_trials": int(np.sum(truth == REST)),
                    "threshold": threshold if policy == "three_class_abstention" else None,
                    "balanced_accuracy": float(balanced_accuracy_score(truth, actions)),
                    **action_metrics(truth, actions),
                }
            )
        class_columns = {int(label): index for index, label in enumerate(model.classes_)}
        for position, source in enumerate(np.flatnonzero(test)):
            run, sample = origins[source]
            guess = raw[position]
            selected = outputs["three_class_abstention"][position]
            trials.append(
                {
                    "participant": int(groups[source]),
                    "run": run,
                    "start_sample": sample,
                    "true_cue": task.cues[truth[position]],
                    "predicted_cue": task.cues[guess],
                    "top_score": float(probabilities[position, guess]),
                    "rest_probability": float(probabilities[position, class_columns[0]]),
                    f"{task.replay[1].lower()}_probability": float(
                        probabilities[position, class_columns[1]]
                    ),
                    f"{task.replay[2].lower()}_probability": float(
                        probabilities[position, class_columns[2]]
                    ),
                    "threshold": threshold,
                    "hold_reason": (
                        "predicted_rest"
                        if guess == REST
                        else "low_score"
                        if selected == REST
                        else ""
                    ),
                    **{
                        policy: task.replay[actions[position]]
                        for policy, actions in outputs.items()
                    },
                }
            )
    return participants, trials, confusion.tolist()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, default="steering")
    parser.add_argument("--subjects", default="1-10", help="Inclusive range, e.g. 1-10")
    parser.add_argument("--data-dir", type=Path, default=Path(".cache/mne"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-rest-limit", default=0.10, type=float)
    args = parser.parse_args()
    try:
        first, last = map(int, args.subjects.split("-"))
        if not 1 <= first <= last <= 109 or last - first < 3:
            raise ValueError
    except ValueError:
        parser.error("--subjects requires at least four IDs in a range within 1-109")
    if not 0 <= args.validation_rest_limit <= 1:
        parser.error("--validation-rest-limit must be in [0, 1]")

    from importlib.metadata import version

    task = TASKS[args.task]
    x, y, groups, origins = load_command_features(range(first, last + 1), task, args.data_dir)
    participants, trials, confusion = evaluate(
        x, y, groups, origins, task, args.validation_rest_limit
    )
    summary = {
        "dataset": "PhysioNet EEGMMIDB v1.0.0",
        "task": args.task,
        "runs": task.runs,
        "cues": task.cues,
        "replay_labels": task.replay,
        "window_seconds": WINDOW_SECONDS,
        "feature_bands_hz": BANDS_HZ,
        "subjects": np.unique(groups).tolist(),
        "trials": len(trials),
        "cue_counts": dict(zip(task.cues, np.bincount(y, minlength=3).tolist(), strict=True)),
        "validation_rest_limit": args.validation_rest_limit,
        "argmax_confusion_counts": confusion,
        "library_versions": {
            key: version(key) for key in ("numpy", "scipy", "scikit-learn", "mne")
        },
        "participant_mean_by_policy": {},
    }
    for policy in (
        "always_hold",
        "forced_binary_motion",
        "three_class_argmax",
        "three_class_abstention",
    ):
        rows = [row for row in participants if row["policy"] == policy]
        summary["participant_mean_by_policy"][policy] = {
            key: float(np.mean([row[key] for row in rows]))
            for key in (
                "balanced_accuracy",
                "rest_false_motion",
                "motion_correct",
                "motion_wrong_direction",
                "motion_held",
            )
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "participants.csv", participants)
    write_csv(args.output_dir / "trials.csv", trials)
    rendered = json.dumps(summary, indent=2) + "\n"
    (args.output_dir / "summary.json").write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
