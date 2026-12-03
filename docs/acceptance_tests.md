# Version 1.1 acceptance tests

## Automated software gates

- All unit tests pass.
- Core Python coverage remains at or above the configured CI threshold.
- Ruff lint checks pass.
- Python sources compile.
- ROS package XML and Gazebo SDF files parse as valid XML.
- EEG participant fit, validation, and test identities remain disjoint.

## Robotics Studio acceptance

| Scenario | Required response |
|---|---|
| Valid built-in signal selected | Sequence loads and the event list is visible |
| Recorded PhysioNet participant selected | Only that participant's stored predictions are replayed |
| JSON or CSV with valid events uploaded | Events are normalized and replayed in timestamp order |
| Unknown intent or invalid confidence uploaded | Import is rejected with a useful error |
| High-confidence left-hand command | Left virtual hand moves and right hand remains unchanged |
| High-confidence right-hand command | Right virtual hand moves and left hand remains unchanged |
| Bilateral reach or grasp | Both virtual arms move toward their target poses |
| Individual finger command | Only the requested virtual finger channel changes |
| Moderate confidence | Motion is slowed by the restricted-speed policy |
| Low confidence | The last safe pose is held |
| Obstacle distance below the configured clearance | SafetyGate returns SAFE_STOP and motion is held |
| Explicit emergency-stop intent | Both virtual arms hold their current safe pose |
| REST or HOLD event | No new movement target is applied |
| Playback reaches the end | Final pose and event audit remain inspectable |
| Export event audit | CSV contains intent, confidence, decision, output, and reason |
| Export joint telemetry | CSV contains the left and right joint-state timeline |

## Robot safety scenarios

| Scenario | Required response |
|---|---|
| No EEG message after startup | Publish zero velocity |
| EEG stream exceeds the timeout | Publish zero velocity |
| Missing lidar | Fail closed and publish zero velocity |
| Obstacle inside the configured distance | SafetyGate outputs SAFE_STOP |
| Emergency-stop topic is true | Immediate zero velocity |
| Malformed prediction JSON | Reject message and publish zero velocity |
| Low confidence | Stop |
| Moderate confidence with clear lidar | Restricted shared-control motion |
| High confidence with clear lidar | Normal shared-control motion |
| ROS node shutdown | Publish zero velocity before exit |

## Research acceptance criteria

- Publish participant-level results, not only an overall mean.
- Compare at least two declared baselines on identical folds.
- Select confidence thresholds on validation data, never on the test participant.
- Preserve raw trial predictions for audit and robot replay.
- Label prerecorded EEG plus Gazebo as open-loop software validation.
- Do not claim medical, clinical, or physical-robot safety.
- Keep simulator demonstration gestures distinct from EEG classes actually supported by a dataset.

## Work remaining outside this repository

The Gazebo graphical acceptance run requires Ubuntu 24.04, ROS 2 Jazzy, and Gazebo Harmonic.
A closed-loop EEG experiment requires live hardware, synchronized task design, informed consent,
institutional ethics approval, and supervised risk controls. Robotics Studio itself is a
software-only kinematic simulation and does not connect to physical actuators.
