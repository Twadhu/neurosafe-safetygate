from __future__ import annotations

import argparse
import json
from pathlib import Path

from .eeg_pipeline import (
    run_cross_subject_evaluation,
    run_model_benchmark,
    train_subject_model,
)
from .finger_bci_dataset import inspect_finger_bci_dataset
from .hand_selection import run_bciciv2a_hand_selection
from .robot_simulator import run_robot_demo
from .safety_gate import SafetyGate, SafetyGateConfig
from .simulation import run_experiment, run_threshold_sweep


def _config(path: str) -> SafetyGateConfig:
    return SafetyGateConfig.from_json(path)


def _parse_subjects(value: str) -> set[int]:
    subjects: set[int] = set()
    for item in value.split(","):
        if "-" in item:
            start, end = (int(number) for number in item.split("-", 1))
            if end < start:
                raise ValueError("Subject ranges must be ascending")
            subjects.update(range(start, end + 1))
        else:
            subjects.add(int(item))
    return subjects


def _parse_session(value: str) -> str | int | None:
    normalized = value.strip().lower()
    if normalized == "offline":
        return "offline"
    if normalized == "all":
        return "all"
    try:
        session = int(normalized)
    except ValueError as exc:
        raise ValueError("Session must be 'offline', 'all', or a session number") from exc
    if session < 1:
        raise ValueError("Online session numbers start at 1")
    return session


def main() -> None:
    parser = argparse.ArgumentParser(prog="neurosafe")
    subparsers = parser.add_subparsers(dest="command", required=True)

    simulate = subparsers.add_parser("simulate", help="Compare direct control with SafetyGate")
    simulate.add_argument("--config", default="config/default.json")
    simulate.add_argument("--trials", type=int, default=500)
    simulate.add_argument("--seed", type=int, default=42)
    simulate.add_argument("--output", default="artifacts/simulation_trials.csv")
    simulate.add_argument("--summary", default="artifacts/simulation_summary.json")

    sweep = subparsers.add_parser("sweep", help="Evaluate safety threshold trade-offs")
    sweep.add_argument("--trials", type=int, default=1000)
    sweep.add_argument("--seed", type=int, default=42)
    sweep.add_argument("--output", default="artifacts/threshold_sweep.csv")

    robot = subparsers.add_parser("robot-demo", help="Run the deterministic 2D robot demo")
    robot.add_argument("--output", default="artifacts/robot_demo.csv")

    eeg = subparsers.add_parser("train-eeg", help="Train the PhysioNet CSP + LDA baseline")
    eeg.add_argument("--subject", type=int, default=1)
    eeg.add_argument("--output", default="artifacts/eeg_subject_001.joblib")

    cross_subject = subparsers.add_parser(
        "evaluate-eeg",
        help="Run participant-disjoint PhysioNet motor-imagery evaluation",
    )
    cross_subject.add_argument(
        "--subjects",
        default="1-10",
        help="Comma-separated IDs and ranges, for example 1-10,12,14",
    )
    cross_subject.add_argument("--data-dir", default=".cache/mne")
    cross_subject.add_argument("--output-dir", default="artifacts/physionet_cross_subject")

    benchmark = subparsers.add_parser(
        "benchmark-eeg",
        help="Compare EEG baselines on participant-disjoint folds",
    )
    benchmark.add_argument("--subjects", default="1-10")
    benchmark.add_argument("--data-dir", default=".cache/mne")
    benchmark.add_argument("--output-dir", default="artifacts/physionet_benchmark")

    hand_selection = subparsers.add_parser(
        "evaluate-hand-selection",
        help="Evaluate left/right hand imagery on BCI Competition IV-2a",
    )
    hand_selection.add_argument("--subjects", default="1-9")
    hand_selection.add_argument("--data-dir", default="data/raw/bci_iv_2a")
    hand_selection.add_argument(
        "--output-dir",
        default="artifacts/bci_iv_2a_hand_selection",
    )

    finger_inspect = subparsers.add_parser(
        "inspect-finger-bci",
        help="Count finger-task events without loading the large EEG arrays",
    )
    finger_inspect.add_argument("--data-dir", default="data/raw/finger_bci")
    finger_inspect.add_argument("--task", choices=("MI", "ME"), default="MI")
    finger_inspect.add_argument("--subjects", default="1-21")
    finger_inspect.add_argument("--session", default="offline")
    finger_inspect.add_argument("--classes", type=int, choices=(2, 3, 4), default=4)

    args = parser.parse_args()
    if args.command == "simulate":
        gate = SafetyGate(_config(args.config))
        _, metrics = run_experiment(
            gate,
            args.trials,
            args.seed,
            args.output,
            args.summary,
        )
        print(json.dumps(metrics, indent=2))
        print(f"Trial log: {Path(args.output).resolve()}")
        print(f"Summary: {Path(args.summary).resolve()}")
    elif args.command == "sweep":
        rows = run_threshold_sweep(args.trials, args.seed, args.output)
        print(json.dumps(rows, indent=2))
        print(f"Threshold study: {Path(args.output).resolve()}")
    elif args.command == "robot-demo":
        records = run_robot_demo(args.output)
        print(json.dumps([record.__dict__ for record in records], indent=2))
        print(f"Robot path: {Path(args.output).resolve()}")
    elif args.command == "train-eeg":
        result = train_subject_model(args.subject, args.output)
        print(json.dumps(result.__dict__, indent=2))
    elif args.command == "evaluate-eeg":
        subjects = _parse_subjects(args.subjects)
        result = run_cross_subject_evaluation(
            subjects,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            config=_config("config/default.json"),
        )
        print(json.dumps(result.__dict__, indent=2))
    elif args.command == "benchmark-eeg":
        result = run_model_benchmark(
            _parse_subjects(args.subjects),
            data_dir=args.data_dir,
            output_dir=args.output_dir,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "evaluate-hand-selection":
        result = run_bciciv2a_hand_selection(
            args.data_dir,
            subjects=_parse_subjects(args.subjects),
            output_dir=args.output_dir,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "inspect-finger-bci":
        result = inspect_finger_bci_dataset(
            args.data_dir,
            task=args.task,
            subjects=_parse_subjects(args.subjects),
            session=_parse_session(args.session),
            class_count=args.classes,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
