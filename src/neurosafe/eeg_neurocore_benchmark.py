"""Compare recorded PhysioNet baseline probabilities with adaptive NeuroCore replay."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .neurocore_adapter import NeuroCoreEEGAdapter

LABELS = ("REST", "LEFT", "RIGHT")


def _metrics(truth, predicted):
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    valid = predicted >= 0
    rest = truth == 0
    motion = ~rest
    return {
        "trials": len(truth),
        "accuracy": float(np.mean(predicted[valid] == truth[valid])) if valid.any() else 0.0,
        "coverage": float(np.mean(valid)),
        "false_positive_motion_rate": float(np.mean(predicted[rest] != 0)),
        "false_negative_motion_rate": float(np.mean(predicted[motion] == 0)),
        "wrong_direction_rate": float(np.mean((predicted[motion] > 0) & (predicted[motion] != truth[motion]))),
    }


def run_recorded_eeg_comparison(
    input_path: str | Path = "reports/fusion_study/eeg_steering_window_probs.npz",
    output_dir: str | Path = "artifacts/neurocore_p2_eeg",
    *,
    epochs: int = 3,
) -> dict:
    data = np.load(input_path, allow_pickle=False)
    # P stores three temporal windows x three class probabilities. Averaging
    # windows is the declared recorded baseline; no test participant is trained.
    probabilities = data["P"].mean(axis=1)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    labels, groups, split = data["y"], data["g"], data["split"]
    train, test = split == "val", split == "test"
    if not train.any() or not test.any() or set(groups[train]) & set(groups[test]):
        raise ValueError("recorded EEG splits must be non-empty and participant-disjoint")
    adapter = NeuroCoreEEGAdapter(LABELS)
    train_indices = np.flatnonzero(train)
    learning_curve = []
    started = time.perf_counter()
    for epoch in range(epochs):
        for index in train_indices:
            adapter.learn(probabilities[index], LABELS[labels[index]], verified=True)
        # Learning speed is measured on a fixed training-replay subset, never test data.
        replay_indices = train_indices[:200]
        correct = sum(
            adapter.infer(probabilities[index]).label == LABELS[labels[index]]
            for index in replay_indices
        )
        learning_curve.append({"epoch": epoch + 1, "training_replay_accuracy": correct / len(replay_indices)})
    training_seconds = time.perf_counter() - started
    test_indices = np.flatnonzero(test)
    baseline = probabilities[test].argmax(axis=1)
    neural = []
    latencies = []
    for index in test_indices:
        started_inference = time.perf_counter()
        result = adapter.infer(probabilities[index])
        latencies.append(time.perf_counter() - started_inference)
        neural.append(LABELS.index(result.label) if result.label else -1)
    report = {
        "dataset": "Recorded PhysioNet EEG steering probability arrays",
        "input": str(input_path), "train_trials": int(train.sum()), "test_trials": int(test.sum()),
        "train_participants": sorted(set(groups[train].tolist())), "test_participants": sorted(set(groups[test].tolist())),
        "epochs": epochs, "learning_curve": learning_curve, "training_seconds": training_seconds,
        "baseline": _metrics(labels[test], baseline), "neurocore": _metrics(labels[test], neural),
        "mean_neural_inference_ms": float(np.mean(latencies) * 1000),
        "p95_neural_inference_ms": float(np.percentile(latencies, 95) * 1000),
        "limitations": "Offline recorded probabilities, not raw EDF retraining or live EEG. No superiority claim from this single fixed split.",
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        names = ("accuracy", "coverage", "false_positive_motion_rate", "false_negative_motion_rate")
        x = np.arange(len(names))
        axes[0].bar(x - 0.18, [report["baseline"][name] for name in names], 0.36, label="baseline")
        axes[0].bar(x + 0.18, [report["neurocore"][name] for name in names], 0.36, label="NeuroCore")
        axes[0].set_xticks(x, ("accuracy", "coverage", "false motion", "missed motion"), rotation=20)
        axes[0].legend()
        axes[1].hist(np.asarray(latencies) * 1000, bins=30)
        axes[1].set(xlabel="inference latency (ms)", ylabel="trials", title="Adaptive runtime cost")
        fig.tight_layout()
        fig.savefig(output / "comparison.png", dpi=150)
    except ImportError:
        pass
    return report


if __name__ == "__main__":
    print(json.dumps(run_recorded_eeg_comparison(), indent=2))
