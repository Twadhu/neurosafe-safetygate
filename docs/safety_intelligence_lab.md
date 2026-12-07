# NeuroSafe Safety Intelligence Lab

## Purpose

The Safety Intelligence Lab is a reproducible fault-injection environment for the existing
NeuroSafe SafetyGate. It evaluates the registered project idea: a robot should not execute every
command prediction automatically. A prediction is checked against confidence, uncertainty,
command age, communication state, emergency-stop state, obstacle clearance, and an independent
directional sensor context.

The page now has two distinct evidence paths: synthetic fault injection and offline replay of
prerecorded PhysioNet EEG. The latter reuses the project's cue-aligned EEG feature pipeline and
passes its held-out class probabilities through the same SafetyGate. Neither path is a live
control study, clinical study, or proof of physical-robot safety.

## What the researcher controls

The Streamlit page provides seeded challenge profiles and individual controls for:

- Prediction accuracy and the rate of confidently wrong predictions.
- Obstacle events and directional sensor conflicts.
- Communication loss and stale command messages.
- Emergency-stop activations.
- Execute/restrict confidence thresholds, maximum normalized entropy, obstacle clearance,
  and command timeout.

The generator records the random seed and labels each injected fault. The same generated
scenarios are replayed during the threshold sweep, so policy comparisons do not silently change
the test set.

## Independent directional veto

The field blocked_commands in RobotContext carries directions that independent local robot
sensors have marked as blocked. If the requested movement is in that set, SafetyGate returns
SAFE_STOP with reason command_conflicts_with_sensor_context, regardless of model confidence.

This is distinct from prediction confidence. Confidence describes the command model's own
certainty; the blocked-direction list describes external evidence from the robot. In a physical
platform, a sensor adapter would need to derive this list from validated local obstacle and
motion constraints. The current stress generator simulates that context.

## Recorded EEG replay

Open the **Recorded EEG replay** tab to load the public PhysioNet EEG Motor Movement/Imagery
Database v1.0.0 through MNE. The default experiment uses the steering protocol:

- Runs 4, 8, and 12: REST, imagined left fist, and imagined right fist.
- Each eligible cue contributes a 2.5-second window from 1.0 to 3.5 seconds after cue onset.
- Features are log-variance in 8-13 Hz and 13-30 Hz bands.
- Logistic regression is fitted on participant-separated training folds; validation participants
  select the existing rest false-motion abstention threshold; held-out participants are not used
  for model fitting or threshold selection.
- The page replays each held-out three-class probability vector through the actual Python
  SafetyGate and reports raw classifier, validation-abstention, and SafetyGate outcomes.

The default participant range is 1-10, matching the repository's existing 900-window pilot.
The user can select a different ascending participant range with at least four participants.
The first run downloads EDF files into .cache/mne/; MNE reuses this cache on later runs.

The EEG adapter maps REST to STOP, LEFT_FIST to LEFT, and RIGHT_FIST to RIGHT. These are
offline replay mappings for the wheeled-robot command vocabulary, not proof that the participant
intended to steer a robot. The EEG dataset contains no synchronized obstacle or lidar readings,
so the recorded-EEG tab does not claim to exercise obstacle vetoes.

**Keep the two evidence sources separate:** the synthetic fault-injection results are generated
by a seeded simulator; the recorded-EEG results come from real public EDF recordings. Do not
combine their trial counts or describe synthetic sensor faults as measured EEG events.

Install and run:

```bash
python -m pip install -e ".[dashboard,eeg]"
python -m streamlit run app/embodied_simulator.py
```


## Replay the recorded EEG in the 3D Gazebo scene

The same three-class CSV exported by the Recorded EEG replay tab can be passed to the ROS 2
replay node. This connects held-out PhysioNet probabilities to the 3D wheeled robot while
keeping the data sources distinct:

1. PhysioNet provides the recorded EEG and the model's REST / LEFT / RIGHT probabilities.
2. The ROS 2 replay node publishes those probabilities as timestamped messages.
3. An input SafetyGate checks confidence and uncertainty against Gazebo's simulated lidar.
4. Accepted LEFT / RIGHT intent biases the event-driven spiking motor selector toward an
   available safe arc or pivot; REST holds the robot.
5. The adaptive body model uses Gazebo odometry feedback, while a motion-level SafetyGate
   checks sensor freshness and swept clearance before velocity is sent to the robot.

Download both the replay CSV and matching SafetyGate config JSON from the lab. Follow
[the ROS 2 and Gazebo replay guide](ros2_gazebo.md) to build and launch the scene. The replay
node selects one participant at a time and publishes a final STOP when the file ends.

This is an offline software-in-the-loop demonstration. The EEG dataset has no synchronized
robot telemetry, so Gazebo lidar is simulated, not part of the EEG recording. The 3D scene
does not establish live intent decoding, physical-robot safety, or clinical performance.

## Reported measures

| Measure | Meaning |
|---|---|
| Prediction accuracy | Fraction of generated predictions matching the generated true command |
| Direct unsafe rate | Fraction of commands that would be unsafe if executed without the gate |
| Gated unsafe rate | Fraction of commands that remain unsafe after the gate decision |
| Unsafe reduction | Relative reduction from the direct unsafe count |
| Coverage | Fraction of trials in which the gate does not output STOP |
| Selective accuracy | Accuracy among commands not stopped |
| False-stop rate | Safe direct-execution cases that the gate nevertheless stops |
| Expected calibration error | Difference between confidence and empirical correctness across bins |
| Multiclass Brier score | Mean squared error of the three-class probability distribution |
| Directional sensor vetoes | Commands stopped because an independent sensor context marked that direction blocked |

RESTRICT is counted as covered because the command is still sent at a reduced speed. In this
prototype, an incorrect restricted command is still counted as an unsafe command. This is a
conservative evaluation rule.

## Important failure mode

A confidence threshold cannot know that a prediction is wrong merely because it is wrong. A
confidently incorrect command in an otherwise clear direction can pass the current policy. The
lab includes an overconfidence challenge and reports how many such commands remain accepted.
The independent directional veto catches a subset of errors when local sensor evidence conflicts
with the requested direction. It does not solve intent misclassification in general.

This limitation motivates the next research stage: validated sensor-to-command consistency,
calibration on held-out participants, and tests using recorded EEG predictions without fitting
thresholds on the final evaluation data.

## Reproduction

From the repository root:

```bash
python -m pip install -e ".[dashboard,dev]"
python -m streamlit run app/embodied_simulator.py
pytest -q
```

Use the Streamlit page navigation to open **Safety Intelligence Lab**. Select a profile, run the
experiment, and download the trial CSV, risk-coverage CSV, and summary JSON. Re-run with the same
seed and settings to reproduce the same synthetic trial set.

## Data and claims boundary

- The synthetic fault-injection tab uses generated command probabilities and generated sensor faults.
- The recorded EEG tab uses public PhysioNet EDF recordings and held-out model predictions.
- PhysioNet cue labels are experimental task annotations, not continuous or independently verified intent.
- EEG confidence values are model scores, not automatically calibrated probabilities.
- No synchronized obstacle telemetry is available in the recorded EEG replay.
- The dashboard evaluates the existing Python SafetyGate; it does not send commands to a physical robot.
- It does not claim clinical benefit, certified safety, or physical-robot validation.
- Live EEG acquisition and a hardware-specific sensor/actuator adapter remain separate milestones.
