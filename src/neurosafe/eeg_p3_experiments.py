"""Multi-seed P2/P3 comparison on recorded participant-disjoint PhysioNet probabilities."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from neurocore import load_runtime_checkpoint, save_runtime_checkpoint

from .neurocore_adapter import NeuroCoreEEGAdapter

LABELS = ("REST", "LEFT", "RIGHT")


def metrics(truth, predicted) -> dict[str, float | int]:
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    valid = predicted >= 0
    rest, motion = truth == 0, truth > 0
    recalls = [float(np.mean(predicted[truth == label] == label)) for label in range(3)]
    return {
        "trials": len(truth),
        "balanced_accuracy": float(np.mean(recalls)),
        "accuracy": float(np.mean(predicted == truth)),
        "decided_accuracy": float(np.mean(predicted[valid] == truth[valid])) if valid.any() else 0.0,
        "coverage": float(np.mean(valid)),
        "false_positive_motion_rate": float(np.mean(predicted[rest] > 0)),
        "false_negative_motion_rate": float(np.mean(predicted[motion] <= 0)),
        "wrong_direction_rate": float(np.mean((predicted[motion] > 0) & (predicted[motion] != truth[motion]))),
    }


def _train(architecture, probabilities, labels, train_indices, epochs, seed):
    adapter = NeuroCoreEEGAdapter(LABELS, seed=seed, architecture=architecture)
    rng = np.random.default_rng(seed)
    curve = []
    started = time.perf_counter()
    for epoch in range(epochs):
        shuffled = rng.permutation(train_indices)
        for index in shuffled:
            adapter.learn(probabilities[index], LABELS[labels[index]], verified=True)
        replay = train_indices[:200]
        correct = sum(
            adapter.infer(probabilities[index]).label == LABELS[labels[index]] for index in replay
        )
        curve.append({"epoch": epoch + 1, "training_replay_accuracy": correct / len(replay)})
    return adapter, curve, time.perf_counter() - started


def _evaluate(adapter, probabilities, labels, indices):
    predictions, latencies = [], []
    for index in indices:
        started = time.perf_counter()
        result = adapter.infer(probabilities[index])
        latencies.append(time.perf_counter() - started)
        predictions.append(LABELS.index(result.label) if result.label else -1)
    return metrics(labels[indices], predictions), np.asarray(latencies), predictions


def run_p3_comparison(
    input_path="reports/fusion_study/eeg_steering_window_probs.npz",
    output_dir="reports/neurocore-p3", *, seeds=(0, 1, 2), epochs=2,
):
    data = np.load(input_path, allow_pickle=False)
    windows = data["P"]
    windows = windows / windows.sum(axis=2, keepdims=True)
    averaged = windows.mean(axis=1)
    averaged /= averaged.sum(axis=1, keepdims=True)
    labels, groups, split = data["y"], data["g"], data["split"]
    train_mask, test_mask = split == "val", split == "test"
    if not train_mask.any() or not test_mask.any() or set(groups[train_mask]) & set(groups[test_mask]):
        raise ValueError("recorded EEG splits must be non-empty and participant-disjoint")
    train_indices, test_indices = np.flatnonzero(train_mask), np.flatnonzero(test_mask)
    baseline = metrics(labels[test_mask], averaged[test_mask].argmax(axis=1))
    runs = []
    final_adapters = {}
    for seed in seeds:
        run = {"seed": seed}
        for architecture, probabilities in (("p2", averaged), ("p3", windows)):
            adapter, curve, training_seconds = _train(
                architecture, probabilities, labels, train_indices, epochs, seed,
            )
            scores, latencies, _ = _evaluate(adapter, probabilities, labels, test_indices)
            run[architecture] = {
                "metrics": scores, "learning_curve": curve,
                "training_seconds": training_seconds,
                "mean_inference_ms": float(latencies.mean() * 1000),
                "p95_inference_ms": float(np.percentile(latencies, 95) * 1000),
            }
            final_adapters[architecture] = adapter
        runs.append(run)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    p3 = final_adapters["p3"]
    checkpoint_path = output / "eeg-temporal-session.json"
    save_runtime_checkpoint(checkpoint_path, p3.associator.checkpoint("cohort"))
    restored = NeuroCoreEEGAdapter(LABELS, architecture="p3")
    restored.associator.restore(load_runtime_checkpoint(checkpoint_path))
    replay_indices = test_indices[:100]
    original = [p3.infer(windows[index]).label for index in replay_indices]
    continued = [restored.infer(windows[index]).label for index in replay_indices]
    retention_exact = original == continued
    for name in p3.associator.runtime.weights("cohort"):
        np.testing.assert_array_equal(
            p3.associator.runtime.weights("cohort")[name],
            restored.associator.runtime.weights("cohort")[name],
        )

    summary = {}
    for architecture in ("p2", "p3"):
        architecture_runs = [run[architecture] for run in runs]
        summary[architecture] = {
            key: {
                "mean": float(np.mean([run["metrics"][key] for run in architecture_runs])),
                "std": float(np.std([run["metrics"][key] for run in architecture_runs])),
            } for key in ("balanced_accuracy", "accuracy", "coverage", "false_positive_motion_rate", "false_negative_motion_rate")
        }
        summary[architecture]["mean_inference_ms"] = float(np.mean([
            run["mean_inference_ms"] for run in architecture_runs
        ]))
        summary[architecture]["training_seconds"] = float(np.mean([
            run["training_seconds"] for run in architecture_runs
        ]))
    report = {
        "dataset": "Recorded PhysioNet EEG steering probability arrays; not raw EDF decoding",
        "input": str(input_path), "train_trials": len(train_indices), "test_trials": len(test_indices),
        "train_participants": sorted(set(groups[train_mask].tolist())),
        "test_participants": sorted(set(groups[test_mask].tolist())),
        "seeds": list(seeds), "epochs": epochs, "baseline": baseline,
        "summary": summary, "runs": runs, "checkpoint_100_trial_behavior_exact": retention_exact,
        "mechanisms": {
            "p2": "window-averaged input, immediate pair-STDP, teacher forcing",
            "p3": "ordered windows, centered signed evidence, EMA/deltas, recurrent competition, error-gated reward-STDP",
        },
        "limitations": (
            "Seeds shuffle training order; NumPy network initialization is deterministic. "
            "Recorded decoder probabilities are reused, so this is not independent raw-EEG validation. "
            "No SafetyGate threshold or application decision threshold was changed."
        ),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    names = ("balanced_accuracy", "coverage", "false_positive_motion_rate", "false_negative_motion_rate")
    x = np.arange(len(names))
    axes[0].bar(x - 0.25, [baseline[name] for name in names], 0.25, label="baseline")
    axes[0].bar(x, [summary["p2"][name]["mean"] for name in names], 0.25, label="P2")
    axes[0].bar(x + 0.25, [summary["p3"][name]["mean"] for name in names], 0.25, label="P3")
    axes[0].set_xticks(x, ("balanced acc.", "coverage", "false motion", "missed motion"), rotation=15)
    axes[0].legend()
    for architecture, color in (("p2", "orange"), ("p3", "green")):
        curve = runs[0][architecture]["learning_curve"]
        axes[1].plot([row["epoch"] for row in curve], [row["training_replay_accuracy"] for row in curve], "o-", label=architecture, color=color)
    axes[1].set(xlabel="epoch", ylabel="training replay accuracy", ylim=(0, 1.05), title=f"Learning curves (seed {seeds[0]})")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    return report


if __name__ == "__main__":
    print(json.dumps(run_p3_comparison(), indent=2))
