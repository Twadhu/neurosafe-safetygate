from __future__ import annotations

import argparse
import json
from pathlib import Path

from .eeg_hierarchical import (
    run_milimbeeg_hierarchical_benchmark,
    run_physionet_hierarchical_benchmark,
)
from .eeg_pipeline import (
    run_cross_subject_evaluation,
    run_model_benchmark,
    train_subject_model,
)
from .embodied.experiment import benchmark as benchmark_embodied
from .embodied.experiment import plasticity_ablation as run_plasticity_ablation
from .embodied.world import SCENES
from .hand_selection import run_bciciv2a_hand_selection
from .hand_simulator import run_hand_demo
from .integrated_simulation import SCENARIOS as INTEGRATED_SCENARIOS
from .integrated_simulation import SOURCE_MODES as INTEGRATED_SOURCE_MODES
from .integrated_simulation import (
    IntegratedSimulationConfig,
    run_integrated_mission,
    run_paired_ablation,
)
from .milimbeeg_dataset import run_milimbeeg_hand_evaluation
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

    embodied = subparsers.add_parser("embodied", help="Compare embodied delivery controllers")
    embodied.add_argument("--scene", choices=SCENES, action="append")
    embodied.add_argument("--seed", type=int, action="append")
    embodied.add_argument("--output", type=Path, help="Write the JSON report to this file")

    ablation = subparsers.add_parser(
        "embodied-ablation",
        help="Compare adaptive-spiking motor learning with plasticity enabled and disabled",
    )
    ablation.add_argument("--scene", choices=SCENES, action="append")
    ablation.add_argument("--seed", type=int, action="append")
    ablation.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/embodied_plasticity_ablation.json"),
        help="Write the paired ablation report to this file",
    )

    integrated = subparsers.add_parser(
        "integrated-sim",
        help="Run three-channel spiking fusion through both gates and the 2-D motor world",
    )
    integrated.add_argument("--scenario", choices=INTEGRATED_SCENARIOS, action="append")
    integrated.add_argument("--seed", type=int, action="append")
    integrated.add_argument("--source", choices=INTEGRATED_SOURCE_MODES, default="scripted")
    integrated.add_argument("--ablation", action="store_true", help="Pair fixed and bounded learning")
    integrated.add_argument("--no-learning", action="store_true", help="Disable learning for one run")
    integrated.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/integrated_simulation.json"),
        help="Write the complete audit report, including per-tick traces",
    )

    hand = subparsers.add_parser(
        "hand-demo",
        help="Run the deterministic bilateral whole-hand kinematic demo",
    )
    hand.add_argument("--output", default="artifacts/hand_demo.csv")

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

    milimbeeg = subparsers.add_parser(
        "evaluate-milimbeeg",
        help="Evaluate rest and left/right hand closing on MILimbEEG",
    )
    milimbeeg.add_argument("--subjects", default="1-10")
    milimbeeg.add_argument("--data-dir", default=".cache/milimbeeg")
    milimbeeg.add_argument("--output-dir", default="artifacts/milimbeeg_hand_control")

    hierarchical_eeg = subparsers.add_parser(
        "benchmark-eeg-hierarchical",
        help="Train and compare single-stage and hierarchical EEG decoders",
    )
    hierarchical_eeg.add_argument("--task", choices=("steering", "longitudinal"), default="steering")
    hierarchical_eeg.add_argument("--subjects", default="1-10")
    hierarchical_eeg.add_argument("--data-dir", default=".cache/mne")
    hierarchical_eeg.add_argument("--output-dir", default="artifacts/physionet_hierarchical")
    hierarchical_eeg.add_argument("--false-motion-limit", type=float, default=0.10)
    hierarchical_eeg.add_argument("--wrong-direction-limit", type=float, default=0.20)
    hierarchical_eeg.add_argument(
        "--rest-baseline-trials",
        type=int,
        default=0,
        help="Use this many initial confirmed REST trials per participant for baseline calibration",
    )

    hierarchical_milimbeeg = subparsers.add_parser(
        "benchmark-milimbeeg-hierarchical",
        help="Train and compare hierarchical hand-intent decoders on MILimbEEG",
    )
    hierarchical_milimbeeg.add_argument("--subjects", default="1-10")
    hierarchical_milimbeeg.add_argument("--data-dir", default=".cache/milimbeeg")
    hierarchical_milimbeeg.add_argument(
        "--output-dir", default="artifacts/milimbeeg_hierarchical"
    )
    hierarchical_milimbeeg.add_argument("--false-motion-limit", type=float, default=0.10)
    hierarchical_milimbeeg.add_argument("--wrong-direction-limit", type=float, default=0.20)
    hierarchical_milimbeeg.add_argument(
        "--rest-baseline-trials",
        type=int,
        default=0,
        help="Use this many initial confirmed REST trials per participant for baseline calibration",
    )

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
    elif args.command == "embodied":
        result = benchmark_embodied(tuple(args.scene or SCENES), tuple(args.seed or [42]))
        output = json.dumps(result, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output + "\n", encoding="utf-8")
        print(output)
    elif args.command == "embodied-ablation":
        result = run_plasticity_ablation(
            tuple(args.scene or SCENES), tuple(args.seed or [42])
        )
        output = json.dumps(result, indent=2)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
        print(output)
        print(f"Plasticity ablation report: {args.output.resolve()}")
    elif args.command == "integrated-sim":
        seeds = tuple(args.seed or [42])
        scenarios = tuple(args.scenario or ["agreement"])
        if args.ablation:
            result = run_paired_ablation(
                seeds,
                scenarios,
                config=IntegratedSimulationConfig(source_mode=args.source),
            )
        else:
            result = {
                "source": "synthetic 2-D simulation",
                "runs": [
                    run_integrated_mission(
                        seed,
                        scenario,
                        source=args.source,
                        learning=not args.no_learning,
                    )
                    for scenario in scenarios
                    for seed in seeds
                ],
            }
        output = json.dumps(
            result,
            indent=2,
            default=lambda item: item.to_dict() if hasattr(item, "to_dict") else str(item),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
        print(output)
        print(f"Integrated simulation report: {args.output.resolve()}")
    elif args.command == "hand-demo":
        records = run_hand_demo(args.output)
        print(json.dumps([record.__dict__ for record in records], indent=2))
        print(f"Hand motion log: {Path(args.output).resolve()}")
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
    elif args.command == "evaluate-milimbeeg":
        result = run_milimbeeg_hand_evaluation(
            subjects=_parse_subjects(args.subjects),
            data_dir=args.data_dir,
            output_dir=args.output_dir,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "benchmark-eeg-hierarchical":
        result = run_physionet_hierarchical_benchmark(
            subjects=_parse_subjects(args.subjects),
            task=args.task,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            maximum_false_motion_rate=args.false_motion_limit,
            maximum_wrong_direction_rate=args.wrong_direction_limit,
            rest_baseline_trials=args.rest_baseline_trials,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "benchmark-milimbeeg-hierarchical":
        result = run_milimbeeg_hierarchical_benchmark(
            subjects=_parse_subjects(args.subjects),
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            maximum_false_motion_rate=args.false_motion_limit,
            maximum_wrong_direction_rate=args.wrong_direction_limit,
            rest_baseline_trials=args.rest_baseline_trials,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
