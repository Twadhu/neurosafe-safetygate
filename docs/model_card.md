# Model card: embodied controller, EEG replay and safety policy

## Intended use

- Education and research-method development.
- Reproducible comparison of embodied motor-selection strategies.
- Participant-disjoint EEG benchmarking and offline replay through a robot-safety policy.
- Software-in-the-loop testing of the ROS 2 and Gazebo command path.

## Primary embodied controller

The mobile-robot simulator compares three modes under shared scenarios and seeds:

- Fixed motor gains.
- Adaptive body-model gains with periodic action selection.
- Adaptive body-model gains with event-driven spiking action selection.

The spiking selector and body model are software implementations running on a conventional
processor. Selector update counts are software telemetry; they do not measure total CPU time,
energy use, inference latency or physical neuromorphic hardware performance.

The committed embodied benchmark contains 150 simulated missions across five scenarios and
ten seeds. All missions completed with zero simulated contacts and zero sampled clearance
violations in that benchmark. These results apply only to the declared simulation assumptions.

## Three-class recorded EEG replay

The Safety Intelligence Lab uses the public PhysioNet EEG Motor Movement/Imagery Database
v1.0.0 for an offline steering experiment:

- Runs 4, 8 and 12 provide REST, imagined left fist and imagined right fist cues.
- Eligible windows run from 1.0 to 3.5 seconds after each cue.
- Features are log-variance in the 8-13 Hz and 13-30 Hz bands.
- Logistic regression is evaluated with participant-disjoint fitting, validation and test sets.
- The resulting REST / LEFT / RIGHT probability vectors are passed through the same Python
  SafetyGate used by the synthetic fault-injection lab.

The committed ten-participant pilot contains 900 windows: 450 REST, 230 left-fist and 220
right-fist. The detailed policy comparison and participant-level results are in
[the EEG benchmark report](eeg_command_benchmark.md). Its abstention policy reduced false
movement on REST compared with the raw three-class argmax, but also withheld many movement
trials. The reported scores are exploratory and do not establish reliable intent decoding.

## 3D Gazebo replay

The recorded EEG CSV can be replayed through ROS 2 into the 3D Gazebo mobile robot. An input
SafetyGate evaluates raw probabilities against simulated lidar context. Accepted LEFT / RIGHT
intent biases the event-driven spiking motor selector, while an adaptive body model uses Gazebo
odometry feedback. A second motion-level SafetyGate checks fresh sensors and swept clearance
before velocity is published. The CSV does not contain synchronized robot sensor data; Gazebo
lidar and odometry are generated independently. This is an offline software-in-the-loop test,
not live EEG control.

The world includes an amber, position-defined actuator-gain disturbance region. Inside it, the
ROS 2 node scales forward and turning actuation separately and selects a dedicated body-model
context. The adaptive model estimates the resulting motion change from odometry. This is a
software-injected actuator-gain disturbance, not a simulated material-friction measurement.

## Safety policy

SafetyGate checks prediction validity, confidence, normalized entropy, command age,
communication state, emergency-stop state and available obstacle context. It can return:

- `EXECUTE`: accept the command.
- `RESTRICT`: accept at reduced speed.
- `SAFE_STOP`: output zero movement.

Confidence is not proof that a prediction is correct. A confidently wrong command can still
pass if no independent sensor context contradicts it. The lab deliberately reports this failure
mode rather than presenting the gate as infallible.

## Out-of-scope use

- Diagnosis, treatment, rehabilitation decisions or medical claims.
- Unsupervised control of a physical assistive robot.
- Claims of continuous or live intent recognition from the recorded PhysioNet trials.
- Claims that a conventional CPU implementation is dedicated neuromorphic hardware.
- Claims of certified safety or physical-robot validation.

## Known limitations

- The three-class pilot covers ten participants, not the full PhysioNet cohort.
- EEG windows are cue-aligned and come from a visually cued experimental task.
- Model scores are not automatically calibrated probabilities.
- Gazebo sensor context is simulated and not synchronized to EEG trial timestamps.
- The lightweight embodied simulator omits full robot dynamics, actuator delay and validated
  physical sensor models.
- Hardware use requires an independently reviewed actuator adapter, watchdog, emergency stop,
  measured braking limits and a suitable validation protocol.


## Hierarchical EEG decoder research extension

The repository now includes a separate two-stage research decoder:

1. A motion detector estimates REST versus movement.
2. A direction decoder estimates LEFT versus RIGHT only when movement is accepted.

The model search compares regularised logistic regression, RBF SVM and shrinkage LDA. Feature extraction uses 8-13 Hz and 13-30 Hz motor-cortex log-variance across three temporal windows, plus hemispheric contrasts where the relevant channels exist. The continuous PhysioNet loader filters each run before cutting cue-aligned windows. The MILimbEEG path uses its own dataset loader and remains a separate experiment.

For each held-out participant, two other participants are reserved for model selection, two different participants are reserved for threshold calibration, and all remaining participants are used for fitting. The held-out participant is never used for fitting, model selection or threshold selection. The motion and direction thresholds must satisfy their declared false-motion and wrong-direction budgets for the worst calibration participant, not merely the pooled average. A single-stage model is evaluated on the same outer participants as a reference.

The final research artifact is refit on all selected participants after evaluation. It does not contain a deployment threshold. Both thresholds must be recalibrated on independent participants before any online experiment. This protocol is still offline and cue-aligned, not continuous EEG decoding or physical-robot validation.


## REST baseline personalization and drift adaptation

The hierarchical benchmark can optionally normalize each participant's feature vectors relative
to a small, explicitly REST-labelled calibration block. The first five (or user-selected number
of) REST trials are used to estimate a robust median and MAD scale, then excluded from all scored
data. This is a calibration-assisted experiment and must be compared against the zero-shot
configuration on the same participants.

The `RestBaselineAdapter` supports bounded online baseline updates only when REST is externally
confirmed and an independent signal-quality check passes. It rejects poor-quality and extreme
outlier samples, limits the update step, and requests recalibration after persistent baseline
displacement. It must not update from its own predicted REST labels alone. This is a research
preprocessing utility, not a complete online EEG decoder or certified robot controller.


## Selective motor-intent decisions

The hierarchical EEG benchmark applies an explicit HOLD-first decision layer. Movement must
pass a movement-probability threshold and a separate LEFT/RIGHT confidence threshold. An
independent signal-quality failure or a baseline-recalibration request forces HOLD. Decision
reasons are included in the trial export and summary.

The offline benchmark does not currently measure an independent signal-quality score for each
recorded trial. A live implementation must connect a validated quality monitor before using that
input. The downstream robot SafetyGate remains independent and must not be bypassed.


The EEG data path also includes a lightweight peak-to-peak/flatline quality screen. It rejects
poor-quality trials from fitting and calibration and forces HOLD for poor-quality held-out
trials. This screen is intentionally limited: it does not fully detect ocular, muscular or
line-noise artifacts and is not a clinically validated signal-quality assessment.
