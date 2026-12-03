# Build roadmap

## Milestone 1: Core SafetyGate

- Status: implemented and expanded in version 0.2.
- Deterministic three-state decision logic.
- Hard checks for obstacles, timeout, invalid probabilities, communication, and emergency stop.
- Automated tests and synthetic comparison experiment.
- Calibration, selective prediction, risk-coverage, and threshold-sweep metrics.
- Lightweight 2D differential-drive command simulator.

## Milestone 2: Public EEG baseline

- Status: 10-participant pilot implemented in version 0.3.
- Downloaded correct left/right imagery runs 4, 8, and 12.
- Evaluated 450 trials with leave-one-participant-out isolation.
- Archived participant-level and aggregate results.
- A separate MILimbEEG pipeline supports rest and bilateral hand-closing imagery.

## Milestone 3: Robot simulation and safety integration

- Status: differential-drive ROS 2 and Gazebo integration code implemented.
- Added EEG prediction, safety status, emergency-stop, lidar, and velocity topics.
- Connected SafetyGate to a differential-drive Gazebo robot.
- Added lidar obstacle overrides and a reproducible real-prediction replay node.
- Graphical Gazebo acceptance still requires the documented ROS 2 workstation environment.

## Milestone 4: Research evaluation

- Implemented participant-disjoint EEG baselines and validation-only confidence thresholds.
- Preserve participant-level results and trial-level predictions for audit.
- Compare direct execution with SafetyGate under identical trials.
- Expand cross-session and cross-subject evaluation without tuning on held-out participants.
- Produce reproducible figures, ablation tables, reports, and demonstration material.

## Milestone 5: Robotics Studio digital twin

- Status: implemented as a software-only 3D bilateral upper-limb simulator.
- Added a validated prerecorded signal catalog and JSON/CSV import.
- Added replay of the existing offline PhysioNet pilot predictions by participant and policy.
- Added shoulder, elbow, forearm, wrist, palm, thumb, and four finger-chain kinematics.
- Added whole-hand open/close, pinch, thumb opposition, individual finger-flex demonstrations,
  bilateral reaching, and neutral return.
- Routed requested motion through SafetyGate with restricted-speed trajectories and safe holds.
- Added interactive 3D playback, event audit logs, joint telemetry, and exportable CSV files.
- Added automated tests for signal validation, forward kinematics, replay, and safety decisions.

## Remaining research work

- Improve the EEG decoder and calibration before making stronger movement-intent claims.
- Build a true continuous stream protocol only after offline replay is reproducible.
- Add more validated movement classes only when supported by a suitable dataset.
- Add richer physical geometry and dynamics if a higher-fidelity digital twin is needed.
- Do not infer independent finger intent from the current hand-level EEG datasets.

## Optional physical prototype

- Not part of the current build request.
- Start only after simulation acceptance tests and independent safety engineering.
- Use a local hardware emergency stop independent of AI inference.
- Document wiring, power limits, mechanical limits, failure modes, and reset procedure.
