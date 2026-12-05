# NeuroSafe Upper-Limb Interfaces

This supplementary research branch preserves the virtual arms, voice and text commands, recorded EEG replay, and the historical consolidation evidence. See the [voice and EEG guide](docs/upper_limb_interfaces.md).

## Core project background

**NEXUS 2026 · Innovation & Application Track · Round 2**

**Project title:** NeuroSafe SafetyGate: Confidence-Aware EEG Command Filtering for Assistive Mobile Robots

NeuroSafe SafetyGate is a Python research prototype that places an auditable safety layer between an AI/EEG command predictor and an assistive mobile robot. It checks command confidence and operating context before a command is allowed to pass to the robot.

The registered NEXUS project remains focused on an **assistive mobile robot**. The bilateral upper-limb Robotics Studio and the manual communication board are preserved as supplementary software prototypes. They do not replace the registered project scope and are not evidence of a physical prosthesis or patient-tested system.

## The problem

Motor-imagery EEG decoders can produce uncertain or incorrect movement labels. A direct classifier-to-robot connection can therefore turn a weak prediction into an unwanted movement command. NeuroSafe adds an independent decision layer that can:

- **EXECUTE** a command when confidence and hard safety checks pass.
- **RESTRICT** a command by reducing its simulated speed when confidence is intermediate.
- **SAFE_STOP** and hold the last safe state when confidence is low, data are invalid or stale, communication fails, an obstacle is too close, or an emergency stop is active.

The system is a research prototype, not a certified safety controller or medical device.

## Primary architecture

```text
Public EEG recordings
        |
        v
Preprocessing and motor-imagery features
        |
        v
EEG classifier and class scores
        |
        v
SafetyGate <---- obstacle / timeout / communication / emergency-stop context
        |
        +---- EXECUTE
        +---- RESTRICT
        +---- SAFE_STOP
        |
        v
Differential-drive robot simulation / ROS 2 and Gazebo replay
        |
        v
Auditable decisions, trial logs and robot status
```

The primary evidence path uses public PhysioNet recordings and offline, participant-disjoint evaluation. ROS 2/Gazebo integration code replays held-out predictions with simulated lidar context. The repository does not claim live EEG acquisition or verified physical-robot operation.

## What is implemented

- Configurable Python SafetyGate with confidence thresholds, entropy checks, obstacle limits, stale-command timeout, invalid-probability handling, communication-failure handling and emergency-stop override.
- Three explicit decisions: EXECUTE, RESTRICT and SAFE_STOP.
- Deterministic synthetic safety experiments and risk/coverage threshold sweeps.
- A 10-participant PhysioNet left/right motor-imagery baseline with participant-disjoint folds.
- A separate 900-window steering/abstention experiment that measures false movement during rest and the cost in missed movement commands.
- A Streamlit monitoring dashboard with safety overview, real-EEG metrics, threshold trade-offs, robot demonstration and downloadable trial audit.
- ROS 2/Gazebo software integration with lidar fail-closed handling and a stale-prediction watchdog. A graphical run on a configured ROS 2 workstation is still required before claiming a verified end-to-end Gazebo demonstration.
- Automated tests and GitHub Actions CI. The consolidated NEXUS Round 2 branch passed CI run #97: 118 tests, 90.62% total coverage.

## Verified results: keep the protocols separate

| Experiment | Data | Main result | Interpretation |
|---|---:|---|---|
| Synthetic SafetyGate v0.2 | 2,000 generated scenarios; seed 42 | Direct unsafe rate 31.60%; gated unsafe rate 15.25%; relative reduction 51.74%; coverage 83.65% | Software-behaviour validation only; not EEG or real-world safety evidence |
| PhysioNet cross-subject baseline | 450 EEG trials; 10 participants | Balanced accuracy 52.55%; ECE 0.0503; Brier 0.2552; coverage 6.89%; selective accuracy 48.39% | Weak cross-subject decoding and very conservative command acceptance |
| PhysioNet steering abstention | 900 EEG windows; 10 participants | False motion during rest 54.7% to 14.0%; correct movement output 33.1% to 12.2% | A measurable safety/utility trade-off, not a usable autonomous controller |

The 450-trial baseline, 900-window abstention study, 2,000 synthetic scenarios and the supplementary 60-window Limb Lab replay are different experiments. Their denominators, tasks and protocols must never be pooled into one accuracy figure. See [the Round 2 progress report](docs/nexus_round2_progress_report.md) and [experiment registry](reports/experiment_registry.csv).

## Run the primary project

### Install

Python 3.11 or later is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,eeg,dashboard]"
```

### Main dashboard and safety demonstration

```bash
streamlit run app/dashboard.py
```

### Reproduce the synthetic software experiment

```bash
neurosafe simulate --trials 2000 --seed 42
neurosafe sweep --trials 2000 --seed 42
pytest -q
```

### Reproduce the participant-disjoint EEG baseline

```bash
neurosafe evaluate-eeg --subjects 1-10
neurosafe benchmark-eeg --subjects 1-10
```

The first run downloads the selected public PhysioNet EEGMMIDB files. The dataset is not committed to this repository. See [the research protocol](docs/research_protocol.md), [model card](docs/model_card.md), and [dataset verification addendum](docs/dataset_verification_addendum.md).

### ROS 2 and Gazebo

See [docs/ros2_gazebo.md](docs/ros2_gazebo.md) for the documented Ubuntu 24.04, ROS 2 Jazzy and Gazebo Harmonic setup. The current path is an offline replay of recorded predictions with simulated lidar context. It is not a live BCI loop.

## Supplementary prototypes, not the registered core

### Assistive Communication

The optional Streamlit page provides a manually operated English/Arabic/Vietnamese communication board. A phrase is previewed and requires explicit human confirmation before it is displayed. The EEG research tab is separate from the communication board. It does not send alerts, control a robot or establish patient usability. See [docs/assistive_communication.md](docs/assistive_communication.md).

### Robotics Studio / Limb Lab v4

The optional 3D Robotics Studio provides deterministic text commands, manual joint-position controls and replay of 60 recorded EEG windows from one calibrated PhysioNet participant. It is a software-only upper-limb digital twin. It is not the registered mobile-robot prototype, a physical prosthesis, a live EEG decoder or a clinical result. See [docs/limb_lab_v4_python.md](docs/limb_lab_v4_python.md).

Launch it separately:

```bash
streamlit run app/robotic_simulator.py
```

## User research and current evidence boundary

The current repository contains secondary-source research and software/EEG experiments, but no verified primary interviews, patient study, caregiver survey or user-usability dataset. The team must collect and document genuine user/mentor feedback before describing primary user research as completed. A practical, ethics-aware plan is in [docs/nexus_round2_user_research_plan.md](docs/nexus_round2_user_research_plan.md).

## NEXUS Round 2 package

- [Progress report source](docs/nexus_round2_progress_report.md)
- [Rubric-to-evidence map](docs/nexus_round2_evidence_map.md)
- [Research log](docs/nexus_round2_research_log.md)
- [User research plan](docs/nexus_round2_user_research_plan.md)
- [AI usage declaration draft](docs/ai_usage_declaration.md)
- [Experiment registry](reports/experiment_registry.csv)

## Research integrity and limitations

- Only public EEG recordings are used in the reported EEG experiments.
- No patient or live EEG acquisition is claimed.
- No physical actuator is connected by the current software demonstration.
- The 3D upper-limb model is kinematic visualization, not a validated biomechanical model.
- Synthetic results are not clinical or real-world robot-safety results.
- Offline, cue-aligned EEG replay does not establish continuous real-time BCI performance.
- Confidence thresholds require further calibration and representative external validation.
- No certification, clinical efficacy or medical-device status is claimed.

## References

- Hameed, I., Khan, D. M., Ahmed, S. M., Aftab, S. S., & Fazal, H. (2025). Enhancing motor imagery EEG signal decoding through machine learning: A systematic review of recent progress. *Computers in Biology and Medicine, 185*, 109534. https://doi.org/10.1016/j.compbiomed.2024.109534
- Schalk, G. (2009). *EEG Motor Movement/Imagery Dataset* (version 1.0.0). PhysioNet. https://doi.org/10.13026/C28G6P
- Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: A general-purpose brain-computer interface (BCI) system. *IEEE Transactions on Biomedical Engineering, 51*(6), 1034–1043.
- World Health Organization. (2024, January 2). *Assistive technology*. https://www.who.int/en/news-room/fact-sheets/detail/assistive-technology
- Zhang, L., Shi, P., Wang, S., & Su, X. (2026). A survey of safety control for service robots. *Journal of Automation and Intelligence, 5*(2), 112–125. https://doi.org/10.1016/j.jai.2025.10.002
