# NeuroSafe SafetyGate

NeuroSafe SafetyGate is a confidence-aware safety layer for AI-controlled assistive robots.
It sits between a command predictor and the robot, then returns one of three decisions:
`EXECUTE`, `RESTRICT`, or `SAFE_STOP`.

This repository is the first working stage of Abdullah Abbas's longer NeuroSafe research
plan. The current goal is a reproducible simulation and public-EEG research prototype. The
future goal is safe and adaptive shared control for assistive robots.

## What works in version 1.1

- Configurable SafetyGate decision engine.
- Checks for confidence, uncertainty, obstacles, stale messages, invalid probabilities,
  communication failure, and emergency stop.
- Reproducible synthetic experiment comparing direct control with SafetyGate.
- Risk-coverage threshold sweeps evaluated on identical scenarios.
- ECE, Brier score, selective accuracy, coverage, false rejection, and weighted risk.
- Deterministic 2D differential-drive robot simulation with collision handling.
- CSV trial logs, CSV threshold studies, and JSON summaries.
- Automated unit tests.
- Optional Streamlit monitoring dashboard.
- Interactive Robotics Studio with a 3D bilateral upper-limb digital twin.
- Prerecorded signal library, offline PhysioNet pilot replay, and user JSON/CSV import.
- Articulated shoulder, elbow, wrist, palm, thumb, and finger kinematics.
- Animated robot replay, joint telemetry, event audit logs, and confidence-gated motion.
- PhysioNet left/right motor-imagery evaluation with participant-disjoint folds.
- Real EEG prediction replay through a ROS 2 SafetyGate node.
- Gazebo Harmonic differential-drive robot, lidar, obstacles, and ROS bridge.
- Validation-participant threshold selection without test-participant tuning.
- Direct comparison of log-variance logistic regression and CSP-LDA.
- Fail-closed lidar handling and a stale-prediction watchdog.
- Shared control combining EEG steering with autonomous safe forward motion.
- Real EEG metrics and participant tables in the dashboard.

## Quick start

### Windows PowerShell

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup_windows.ps1
```

### Linux or macOS

```bash
python -m venv .venv
source .venv/bin/activate     # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
neurosafe simulate --trials 2000 --seed 42
neurosafe sweep --trials 2000 --seed 42
neurosafe robot-demo
pytest -q
```

The simulation writes trial-level results to `artifacts/simulation_trials.csv`.

## Reproducible synthetic version 0.2 baseline

Using 2,000 seeded synthetic scenarios with the default thresholds:

| Metric | Result |
|---|---:|
| Prediction accuracy | 72.2% |
| Direct unsafe rate | 31.6% |
| SafetyGate unsafe rate | 15.25% |
| Relative unsafe reduction | 51.74% |
| Coverage | 83.65% |
| Selective accuracy | 81.77% |
| False rejection rate | 5.26% |

These numbers validate software behaviour under a declared synthetic generator. They are not EEG,
clinical, hardware, or real-world safety results.

## Robotics Studio: interactive 3D simulator

Install the dashboard dependencies and launch the main simulation workspace:

```bash
pip install -e ".[dashboard]"
streamlit run app/robotic_simulator.py
```

On Windows PowerShell, run `scripts\run_robotics_studio.ps1` after setup. The studio lets you select a built-in movement sequence, replay one participant from the recorded PhysioNet EEG pilot, or upload a JSON/CSV command sequence. The 3D view animates both articulated arms and hands, while the SafetyGate can execute, restrict, or safely hold each requested movement. See [the Robotics Studio guide](docs/robotics_simulation_studio.md).

The earlier metrics dashboard remains available with `streamlit run app/dashboard.py`.

## Limb Lab v4 in Python

Launch the existing **Robotics Studio** with `streamlit run app/robotic_simulator.py`.
Use its **Signal source** menu for the three **Limb Lab v4** modes: text commands,
manual joint positions, and offline five-class EEG. The modes reuse the project's
Python signal format, SafetyGate, kinematics and 3D playback.
See [the Python Limb Lab guide](docs/limb_lab_v4_python.md).

## Real PhysioNet EEG baseline

Version 0.3 downloads public PhysioNet EEG Motor Movement/Imagery runs 4, 8, and 12. These are
the correct imagined left-versus-right fist runs. It evaluates a 7-30 Hz log-variance plus
logistic-regression baseline with leave-one-participant-out folds. CSP, scaling, or classifier
parameters are never fitted on a held-out participant.

```bash
pip install -e ".[eeg]"
neurosafe evaluate-eeg --subjects 1-10
neurosafe benchmark-eeg --subjects 1-10
```

The executed 10-participant baseline contains 450 real EEG trials. Mean balanced accuracy is
52.55% with a 7.65 percentage-point standard deviation across held-out participants. In version
1.0, each outer test participant has a separate validation participant for threshold selection.
The selected thresholds accept or restrict 6.89% of test commands and stop 93.11%. Selective
accuracy remains only 48.39%, showing that confidence itself does not transfer reliably between
participants. This is an important negative result and a direct target for the next research model.

The comparison baseline produced 52.55% mean balanced accuracy for log-variance logistic
regression and 51.88% for CSP plus shrinkage LDA on identical participant folds.

## Offline command expansion: rest, steering, and longitudinal replay labels

The [new EEG command benchmark](docs/eeg_command_benchmark.md) adds an explicit no-motion
class and measures what happens when the decoder is allowed to abstain. In 900 annotated
windows from 10 PhysioNet participants, the abstention policy reduced false movement
outputs during rest from 54.7% to 14.0%, while also reducing correct movement outputs from
33.1% to 12.2%. These are offline outputs, not physical movements or collision rates.

A separate longitudinal mode maps both-fists and both-feet imagery to `FORWARD` and
`REVERSE` replay labels, respectively. Its software path is tested, but its performance
has not been measured on real recordings in this report. Neither experimental mode is
connected to the ROS 2 actuator or changes the established left/right baseline.

## ROS 2 and Gazebo

The ROS package in `ros2_ws/src/neurosafe_ros` replays real held-out predictions, re-evaluates
them through SafetyGate using live lidar context, and publishes safe `geometry_msgs/Twist`
commands. See [docs/ros2_gazebo.md](docs/ros2_gazebo.md) for Ubuntu 24.04, ROS 2 Jazzy, and
Gazebo Harmonic instructions.

## Repository map

```text
app/                    Robotics Studio and metrics dashboard
data/signals/           Built-in prerecorded demo command sequences
config/                 Safety thresholds
docs/                   Architecture, metrics, protocol, and roadmap
reports/                Versioned, reproducible baseline summaries
src/neurosafe/          Core package, EEG baseline, robotics, and experiments
tests/                  Automated safety and reproducibility tests
artifacts/              Generated models, CSV logs, and figures
```

## Approved next research direction: bilateral virtual prosthetic hands

The approved research plan is hands-first: left and right virtual prosthetic hands, hybrid EEG intent decoding plus a constrained local joint controller, and a measured balance of recognition quality, end-to-end latency, and command stability. This is a planned research direction, not an implemented feature. See the [hands-first research plan](docs/prosthetic_bci_research_plan.md), [hybrid architecture](docs/hands_first_hybrid_architecture.md), and [dataset verification addendum](docs/dataset_verification_addendum.md). Existing robot and ROS 2 demonstrations remain preserved as earlier validation work.

## Hands-first EEG research: bilateral hand intent

The current research milestone is **hand-level control only**. It focuses on rest, left-hand closing, and right-hand closing. Independent finger decoding and the 502.77 GB CMU dataset are deferred.

### MILimbEEG: primary bilateral hand dataset

MILimbEEG provides 60 participants, 16 EEG channels, and motor-imagery labels for rest, left-hand closing, and right-hand closing. NeuroSafe uses the MOABB adapter and processes only the participant IDs selected for each experiment.

The source archive is approximately 0.5 GB compressed (about 1.10 GB as listed by NEMAR). MOABB may download the complete archive once on the first run, then cache it locally under `.cache/milimbeeg/`. The evaluation processes only the requested participants. The data is not committed to GitHub or copied to Google Cloud Storage.

For Python 3.11 or later, install the optional dataset integration:

```bash
pip install -e ".[eeg,datasets]"
```

Run a small five-participant evaluation first:

```bash
neurosafe evaluate-milimbeeg --subjects 1-5
```

The command evaluates rest, left-hand closing, and right-hand closing with participant-disjoint folds. It uses a separate participant for confidence-threshold selection and writes:

```text
artifacts/milimbeeg_hand_control/
    participant_results.csv
    predictions.csv
    milimbeeg_hand_intent.joblib
    summary.json
```

The first experiment uses motor-imagery data only. It reports accuracy, balanced accuracy, macro-F1, movement coverage, false movement during rest, and wrong-hand rate. The saved model is a research artifact and needs independent calibration before any later deployment. This is not clinical validation; the dataset lists only two amputee participants.

### Existing hand-laterality benchmark

BCI Competition IV-2a remains a separate benchmark. Place labelled training files `A01T.gdf` through `A09T.gdf` in `data/raw/bci_iv_2a/`:

```bash
neurosafe evaluate-hand-selection --data-dir data/raw/bci_iv_2a --subjects 1-9
```

The command writes participant results, trial predictions, and a summary to `artifacts/bci_iv_2a_hand_selection/`.

### Bilateral whole-hand kinematic core

The project now includes a software-only 3D bilateral upper-limb simulator. It renders shoulder, elbow, forearm, wrist, palm, thumb, and four finger chains for each hand. It supports reaching, wrist rotation, elbow flexion, grasp/release, pinch, thumb opposition, and individual finger-flex demonstration commands. The replay engine sends each requested action through SafetyGate, slows restricted actions, and preserves the last safe pose on a safe stop.

Launch the interactive simulator with:

```bash
streamlit run app/robotic_simulator.py
```

The deterministic CLI hand demonstration remains available with `neurosafe hand-demo`. The 3D digital twin is a kinematic visualization, not a physical prosthesis controller. Individual-finger commands are simulator demonstrations and are not claimed as independently decoded EEG classes.

PhysioNet remains the existing left/right imagery baseline. MOVING2024 is reserved for a separate later experiment on right-hand open/close and wrist rotation. Finger tapping and independent finger control are not part of the current milestone.

See:
- [MILimbEEG setup guide](docs/milimbeeg_dataset_guide.md)
- [Hands-first research plan](docs/prosthetic_bci_research_plan.md)
- [Hybrid architecture](docs/hands_first_hybrid_architecture.md)
- [Dataset verification addendum](docs/dataset_verification_addendum.md)
- [Cloud cost and lifecycle policy](docs/cloud_cost_and_lifecycle_policy.md)

## Research integrity

This software is an educational research prototype. It is not a medical device and must not
be used to control equipment around people without independent safety engineering, formal
risk assessment, institutional approval, and supervised testing.

## License

This project is licensed under the [MIT License](LICENSE). You may use, copy, modify, and distribute the software under the terms of that license. The software is provided without warranty. See the [LICENSE](LICENSE) file for the full terms.

## Current scientific boundary

The committed real-EEG result is a 10-participant pilot, not a final estimate across all 109
participants. The Gazebo integration is an open-loop replay: PhysioNet EEG was recorded in a
different task context and is not synchronized to the simulated world. It validates the software
and safety-control path, not a closed-loop BCI or medical device.

