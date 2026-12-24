"""Raw PhysioNet P3 experiment for external/Colab execution; no cached probabilities required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .eeg_commands import TASKS, load_multiscale_command_features, participant_folds
from .eeg_p3_experiments import _evaluate, _train, metrics


def _probabilities(x, fit, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if x.shape[1] % 6:
        raise ValueError("expected two bands x three temporal windows")
    reshaped = x.reshape(len(x), 2, 3, -1)
    output = np.zeros((len(x), 3, 3))
    for window in range(3):
        band_probabilities = []
        for band in range(2):
            model = make_pipeline(
                StandardScaler(),
                LogisticRegression(
                    class_weight="balanced", C=0.1, max_iter=2000, random_state=42,
                ),
            )
            model.fit(reshaped[fit, band, window], y[fit])
            band_probabilities.append(model.predict_proba(reshaped[:, band, window]))
        output[:, window] = np.mean(band_probabilities, axis=0)
    output /= output.sum(axis=2, keepdims=True)
    return output


def run_raw_physionet_p3(
    subjects, data_dir=".cache/mne", output_dir="reports/neurocore-p3-raw",
    *, seeds=(0, 1, 2), epochs=2,
):
    """Fit all classifiers inside each held-out-participant fold.

    PhysioNet EDFs are downloaded by MNE when absent. Neural fitting may use the
    fold's fit and validation participants, never its held-out test participant.
    """
    subjects = tuple(sorted({int(value) for value in subjects}))
    if len(subjects) < 4:
        raise ValueError("raw evaluation requires at least four participants")
    x, y, groups, origins = load_multiscale_command_features(subjects, TASKS["steering"], Path(data_dir))
    folds = []
    for fit, validation, test in participant_folds(groups):
        participant = int(groups[test][0])
        probabilities = _probabilities(x, fit, y)
        train_indices = np.flatnonzero(fit | validation)
        test_indices = np.flatnonzero(test)
        averaged = probabilities.mean(axis=1)
        run = {
            "held_out_participant": participant,
            "train_participants": sorted(set(groups[train_indices].tolist())),
            "train_trials": len(train_indices), "test_trials": len(test_indices),
            "baseline": metrics(y[test], averaged[test].argmax(axis=1)),
        }
        for architecture, inputs in (("p2", averaged), ("p3", probabilities)):
            architecture_runs = []
            for seed in seeds:
                adapter, curve, training_seconds = _train(
                    architecture, inputs, y, train_indices, epochs, seed,
                )
                scores, latencies, _ = _evaluate(adapter, inputs, y, test_indices)
                architecture_runs.append({
                    "seed": seed, "metrics": scores, "learning_curve": curve,
                    "training_seconds": training_seconds,
                    "mean_inference_ms": float(latencies.mean() * 1000),
                })
            run[architecture] = architecture_runs
        folds.append(run)
    report = {
        "dataset": "PhysioNet EEGMMIDB v1.0.0 raw EDF via MNE",
        "runs": TASKS["steering"].runs, "subjects": subjects,
        "evaluation": "participant-disjoint fit/validation/test; classifiers refit in every fold",
        "seeds": list(seeds), "epochs": epochs, "folds": folds,
        "inputs": {"features": "two log-bandpowers x three ordered windows on motor channels/contrasts", "trials": len(y)},
        "origins": origins,
        "limitations": "Offline motor-imagery research only; not clinical validation or live SafetyGate authorization.",
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", default="1-20", help="inclusive participant range")
    parser.add_argument("--data-dir", default=".cache/mne")
    parser.add_argument("--output-dir", default="reports/neurocore-p3-raw")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    first, last = map(int, args.subjects.split("-"))
    report = run_raw_physionet_p3(
        range(first, last + 1), args.data_dir, args.output_dir, epochs=args.epochs,
    )
    print(json.dumps({"output": args.output_dir, "folds": len(report["folds"])}, indent=2))


if __name__ == "__main__":
    main()
