# NeuroSafe SafetyGate: NEXUS system architecture

## Registered project scope

The NEXUS 2026 project is a confidence-aware safety layer for an EEG-commanded assistive **mobile robot**. The primary demonstrator is the differential-drive mobile-robot simulation and its ROS 2/Gazebo software integration. The upper-limb Robotics Studio and manual communication board are supplementary prototypes and are not substituted for the registered mobile-robot scope.

## Primary end-to-end flow

1. **EEG data source:** public PhysioNet EEGMMIDB recordings, used offline.
2. **Preprocessing and feature extraction:** the documented pilot uses band-pass filtering and channel-wise log-variance features.
3. **Classifier:** produces candidate REST, LEFT_FIST or RIGHT_FIST labels and scores.
4. **Safety context:** obstacle distance, command age, communication state, probability validity and emergency-stop state.
5. **SafetyGate:** emits EXECUTE, RESTRICT or SAFE_STOP.
6. **Robot command adapter:** maps approved outputs to differential-drive steering commands.
7. **Demonstrator:** deterministic Python simulator and a ROS 2/Gazebo replay path.
8. **Audit:** event decisions, confidence, reasons, command output and trial-level CSV/JSON records.

## Safety decision policy

| Decision | Rule | Simulated result |
|---|---|---|
| EXECUTE | Confidence meets the execute threshold and all hard checks pass | Pass the requested command |
| RESTRICT | Confidence is between the restrict and execute thresholds | Pass the command at reduced speed |
| SAFE_STOP | Low confidence, excessive uncertainty, obstacle too close, stale command, invalid probabilities, communication failure or emergency stop | Publish/retain STOP and hold a safe state |

The default research configuration uses execute threshold 0.80, restrict threshold 0.60, maximum normalized entropy 0.95, a 500 ms command timeout, a 0.35 m minimum obstacle distance and a restricted speed scale of 0.35. These are experimental software parameters, not certified safety limits.

## Existing software modules

- `src/neurosafe/safety_gate.py`: decision policy and hard safety overrides.
- `src/neurosafe/eeg_pipeline.py`: public EEG preprocessing and classifier workflow.
- `src/neurosafe/selective.py`: confidence/rejection and risk-coverage analysis.
- `src/neurosafe/robot_simulator.py`: deterministic differential-drive simulation.
- `ros2_ws/src/neurosafe_ros`: ROS 2 replay and SafetyGate nodes.
- `app/dashboard.py`: monitoring dashboard and experiment views.
- `app/robotic_simulator.py`: supplementary upper-limb digital twin.
- `app/pages/1_Assistive_Communication.py`: supplementary manual communication board.

## Verification boundaries

The repository contains executable software, test suites and offline model outputs. CI validates Python code, tests and selected ROS package/world files. The current evidence does not establish a live EEG stream, a physical mobile robot test, a clinical trial or compliance with a robot-safety standard. A graphical Gazebo acceptance run on the documented ROS 2 workstation remains to be captured as a demonstration artifact.
