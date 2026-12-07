"""Recorded EEG cohort screening and matched REST-calibration comparison."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .eeg_adaptation import normalize_subjects_with_rest_baseline, quality_flags_from_origins
from .eeg_commands import TASKS, load_multiscale_command_features
from .eeg_hierarchical import run_hierarchical_benchmark

REST_TRIALS = 5


def screen_cohort(labels: np.ndarray, groups: np.ndarray, origins: list) -> dict:
    """Predeclare quality eligibility without inspecting any model predictions."""

    quality = quality_flags_from_origins(origins)
    if labels.shape != groups.shape or labels.shape != quality.shape:
        raise ValueError("cohort labels, groups and quality flags must align")
    records = []
    for subject in sorted(set(groups.tolist())):
        selected = (groups == subject) & quality
        counts = [int(np.sum(selected & (labels == label))) for label in (0, 1, 2)]
        # Reserve five neutral trials and at least one quality-approved scored trial per class.
        eligible = counts[0] >= REST_TRIALS + 1 and min(counts[1:]) >= 1
        records.append({
            "participant": int(subject),
            "quality_approved_rest": counts[0],
            "quality_approved_left": counts[1],
            "quality_approved_right": counts[2],
            "eligible": eligible,
            "reason": "eligible" if eligible else "insufficient_quality_approved_trials",
        })
    return {
        "rule": "At least six quality-approved REST and one LEFT and RIGHT trial each.",
        "participants": records,
        "eligible_subjects": [row["participant"] for row in records if row["eligible"]],
        "excluded_subjects": [row["participant"] for row in records if not row["eligible"]],
    }


def main() -> None:
    output = Path("artifacts/physionet_unseen_30")
    output.mkdir(parents=True, exist_ok=True)
    requested = list(range(1, 31))
    x, y, groups, origins = load_multiscale_command_features(
        requested, TASKS["steering"], Path(".cache/mne")
    )
    screening = screen_cohort(y, groups, origins)
    screening["requested_subjects"] = requested
    screening["missing_subjects"] = sorted(set(requested) - set(groups.tolist()))
    (output / "cohort_screening.json").write_text(
        json.dumps(screening, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(screening, indent=2), flush=True)
    if len(screening["eligible_subjects"]) < 8:
        raise RuntimeError("Fewer than eight eligible participants; no model result is reported.")

    included = np.isin(groups, screening["eligible_subjects"])
    x, y, groups = x[included], y[included], groups[included]
    origins = [origin for origin, keep in zip(origins, included, strict=True) if keep]
    _, scoring_mask, metadata = normalize_subjects_with_rest_baseline(
        x, y, groups, origins, rest_trials_per_subject=REST_TRIALS
    )
    common = {
        "dataset": "PhysioNet EEG Motor Movement/Imagery Database v1.0.0",
        "task": "steering",
        "class_names": TASKS["steering"].replay,
        "feature_profile": "continuous-run motor-cortex multiscale log-variance v1",
    }
    raw = run_hierarchical_benchmark(
        x[scoring_mask], y[scoring_mask], groups[scoring_mask],
        [origin for origin, keep in zip(origins, scoring_mask, strict=True) if keep],
        output / "matched_uncalibrated", **common,
    )
    calibrated = run_hierarchical_benchmark(
        x, y, groups, origins, output / "rest_calibrated",
        rest_baseline_trials=REST_TRIALS, **common,
    )
    report = {
        "cohort": screening,
        "scored_trials_per_arm": len(y[scoring_mask]),
        "reserved_rest_trials": metadata["calibration_trials_excluded"],
        "uncalibrated": raw["comparison"],
        "rest_calibrated": calibrated["comparison"],
        "limitations": (
            "Conditional on eligible participants, not all requested participants. "
            "Both arms score identical trials and use disjoint participant roles. "
            "Offline cue-based evaluation, not continuous live EEG."
        ),
    }
    (output / "matched_comparison.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
