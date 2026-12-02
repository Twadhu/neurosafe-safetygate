# NeuroSafe Prosthetics: Research Expansion Plan

## 1. Research direction

NeuroSafe is being extended from a left/right mobile-robot steering demo into a research platform for EEG-driven **virtual upper- and lower-limb prostheses**.

The proposed research question is:

> Can a hierarchical, participant-adaptive, low-latency EEG decoder identify intended limb and movement primitives, then drive a four-limb prosthesis simulation while a confidence-aware safety controller suppresses uncertain or unstable commands?

The target demonstrator is a virtual bilateral upper-limb and lower-limb prosthesis:
- Left and right hands with articulated fingers and wrists.
- Left and right legs with knee and ankle joints.
- A visible EEG-to-intent-to-motion pipeline.
- A confidence-aware controller that can hold, slow, or reject uncertain commands.

This is a research simulator, not a medical device. No physical prosthesis or human-worn actuator is to be controlled by this project.

## 2. Scientific boundary: do not claim more than the datasets measure

The current PhysioNet EEGMMIDB experiment is useful as a reproducible baseline, but it does not contain all movements required by the proposed simulator.

| Source | What it supports | What it does not establish |
|---|---|---|
| PhysioNet EEGMMIDB | Rest, left/right fist imagery, both-fists imagery, both-feet imagery; 64 EEG channels at 160 Hz | Individual finger classes, separate left/right foot commands, knee/ankle joint trajectories |
| BCI Competition IV-2a / BNCI 2014-001 | Four-class imagery: left hand, right hand, feet, tongue; 22 EEG channels at 250 Hz, 9 participants | Individual fingers or independent left/right leg movement |
| MOVING2024 | Rest and right-hand open/close, wrist rotation, finger tapping; 32-channel dry EEG with synchronized virtual-glove kinematics, 11 participants | A complete five-finger independent-control dataset or lower-limb control |
| Finger motor-imagery datasets | Individual-finger imagery labels; one dataset has 20 participants and 65 channels at 512 Hz | Continuous independent finger-joint trajectories unless the associated kinematic labels explicitly support them |
| MILimbEEG | Left/right hand closing and left/right foot dorsal/plantar flexion; 60 volunteers, over 8,680 four-second recordings, 16-channel dry EEG at 125 Hz; includes some clinical participants, including amputees | Evidence that performance generalizes to every amputee or to every prosthetic joint |
| Ankle dorsiflexion/plantarflexion dataset | Ankle imagery versus rest, 28 EEG channels and 4 EOG channels at 250 Hz, six participants, static and moving exoskeleton conditions | Knee, hip, toe, or full walking control |

The original PhysioNet labels must continue to be interpreted by run. T1/T2 refer to left/right fists in unilateral runs, but both fists/both feet in bilateral runs. These protocols must not be pooled as if they were the same movement classes.

### Dataset references

- PhysioNet EEGMMIDB: https://physionet.org/content/eegmmidb/1.0.0/
- BCI Competition IV-2a / NEMAR: https://nemar.org/dataset/nm000139
- MOVING2024: https://nemar.org/dataset/nm000293
- Random and Sequential Order Finger Motor Imagery: https://nemar.org/dataset/on008446
- MILimbEEG: https://nemar.org/dataset/nm000328
- Ankle dorsiflexion/plantarflexion: https://doi.org/10.5281/zenodo.14672334
- EEG-BCI dataset for real-time robotic hand control at individual finger level: https://doi.org/10.1184/R1/29104040

Before training, inspect each dataset's version, license, participant metadata, event definitions, session structure, and actual availability. In particular, verify the number and characteristics of amputee participants in MILimbEEG before making any amputee-specific claim.

## 3. Hierarchical movement decoder

Do not train one flat classifier with dozens of labels as the first solution. Use a hierarchy so each decision has a defined purpose and can be measured independently.

### Stage A: signal-quality and intent gate

1. Check that the EEG window is present, finite, and sufficiently clean.
2. Detect rest/no-command versus attempted movement.
3. If signal quality is poor, confidence is low, or the decision is unstable, output **HOLD**.
4. Do not interpret a rest interval in a public cued dataset as proof that the participant consciously intended to stop.

### Stage B: effector selection

For supported datasets, identify the intended effector:
- Left hand
- Right hand
- Left foot / ankle
- Right foot / ankle
- No movement

Where the dataset only supports both feet or both hands, preserve those labels as separate protocol-specific classes. Do not manufacture left/right labels from bilateral recordings.

### Stage C: movement primitive

**Hands**
- Open hand
- Close hand / grasp
- Finger tapping
- Wrist rotation

**Feet and legs**
- Left/right ankle dorsiflexion
- Left/right plantarflexion
- Later: knee flexion/extension only after obtaining suitable labelled data

**Individual fingers**
- Thumb, index, middle, ring, little finger as separate imagery classes where supported.
- Start with one intended finger at a time.
- Independent simultaneous multi-finger control is a separate multi-label problem and requires suitable data. A five-class finger classifier is not proof of independent five-finger actuation.

### Stage D: movement amount and trajectory

Initially decode discrete movement primitives. Use the simulator's local joint controller to produce smooth, constrained motion.

Only attempt continuous angle, force, or trajectory prediction when a dataset supplies synchronized continuous kinematic targets, such as virtual-glove measurements. Do not infer continuous joint angles from class labels alone.

## 4. Accuracy and generalization strategy

Compare models on exactly the same participant and session splits:

1. **Reference baseline:** current log-variance plus logistic regression.
2. **FBCSP + shrinkage LDA:** frequency-band spatial filtering baseline.
3. **Riemannian geometry:** covariance/tangent-space features with a lightweight classifier.
4. **Compact deep model:** EEGNet or a similarly small temporal-spatial network.

The goal is not to assume that the most complex model wins. Select the model using validation participants/sessions only, then evaluate once on untouched test participants/sessions.

Evaluate three distinct settings:
- Within-participant, cross-session: calibration data and test data come from different sessions.
- Cross-participant: the test participant is completely unseen during training and model selection.
- Personal calibration: measure whether a short, explicitly reported calibration phase improves that participant's results.

Prevent leakage:
- Never split overlapping windows from the same trial across training and test.
- Fit normalization, spatial filters, feature selection, calibration, and thresholds inside training/validation folds only.
- Keep a participant-level and session-level audit trail.
- Report per-participant results, not only one pooled mean.

## 5. Real-time and low-latency strategy

The current offline pipeline uses zero-phase filtering for retrospective analysis. That processing must not be reused unchanged in a live stream because it relies on samples on both sides of a window.

A future streaming decoder must use:
- Stateful causal filters with preserved filter state.
- A ring buffer for incoming EEG samples.
- Overlapping windows, with a benchmark of multiple window lengths (for example 0.5, 1.0, and 1.5 seconds).
- A fixed update interval (for example 100-250 ms) measured on the target computer.
- Lightweight feature extraction and model inference.
- Temporal stabilization using hysteresis or a short voting rule, with its added delay measured rather than hidden.

Report:
- Window duration.
- Update interval.
- Processing time per update.
- End-to-end decision latency, median and 95th percentile.
- Time from cue/onset to stable command.
- False activations per minute during rest.
- Command switching/jitter rate.

A faster output is not automatically a better BCI. Report the accuracy-latency trade-off at each window length.

## 6. Four-limb prosthesis digital twin

Replace the differential-drive robot as the primary demonstrator with a virtual articulated prosthesis.

### Upper limbs
- Two prosthetic hands.
- Five articulated fingers per hand.
- Thumb opposition and grasp pose.
- Wrist rotation and flexion/extension.
- Optional elbow joint in a later phase.

### Lower limbs
- Two prosthetic legs.
- Knee flexion/extension.
- Ankle dorsiflexion/plantarflexion.
- Foot pose and stance/swing visualization.
- Full walking gait only after validated gait-intent data and a separate gait controller are available.

The EEG decoder should output a semantic intent, not raw motor torque. A local joint controller should turn that intent into smooth, bounded trajectories.

The simulation should display:
- Selected limb and movement.
- Predicted class and score.
- SafetyGate decision and reason.
- Joint target and current joint position.
- Command latency and signal-quality state.
- HOLD state when confidence or signal quality is insufficient.

## 7. Safety controller

Keep the SafetyGate as a distinct layer between decoder and virtual joints.

Required rules:
- HOLD on invalid, stale, missing, or low-quality input.
- HOLD on unstable command transitions.
- Limit joint angle, angular velocity, and acceleration.
- Prevent impossible joint combinations and self-collision in the digital twin.
- Require a deliberate re-arm after emergency stop.
- Log the raw prediction, confidence, selected action, gate decision, reason, and simulated joint response.

Do not treat a confidence score as a calibrated probability unless calibration is tested on held-out data.

## 8. Evaluation protocol and competition evidence

Report the following for every task and dataset:

| Dimension | Required measures |
|---|---|
| Classification | Balanced accuracy, macro-F1, per-class precision/recall, confusion matrix |
| Selective control | Coverage, false movement during rest, wrong-effector rate, false rejection |
| Calibration | ECE, Brier score, reliability plot |
| Speed | Median and 95th-percentile inference and end-to-end latency |
| Stability | Unwanted command switches, command jitter, time to stable output |
| Functional simulation | Successful grasp/release, correct limb selection, ankle target completion, task completion time |
| Generalization | Per-participant and per-session results, cross-session and cross-participant gaps |
| Practicality | Calibration time, number of calibration trials, data requirements |

Use matched baselines and identical held-out folds. Preselect the validation operating target and report the untouched test result even when the target is missed. Report confidence intervals or participant-level distributions where appropriate.

## 9. Phased implementation

1. **Research specification:** freeze the current EEG baseline and document the new target, labels, and dataset limits.
2. **Dataset adapters:** add separate loaders and metadata checks for the selected hand, finger, and leg datasets.
3. **Model benchmark:** compare the baseline, FBCSP, Riemannian, and compact deep model under leakage-free splits.
4. **Streaming replay:** feed recorded EEG through causal filters and the real-time inference loop; measure latency.
5. **Prosthesis digital twin:** implement articulated hands and legs, semantic actions, joint constraints, and an audit panel.
6. **Integrated evaluation:** replay held-out EEG through the decoder, SafetyGate, and simulation; publish reproducible results.
7. **Clinical relevance review:** only after the offline and simulation evidence is stable, assess whether an ethically approved study with people with limb loss is feasible.

## 10. Claims policy

Until the relevant experiments are completed, describe the system as an **EEG-driven virtual prosthesis research prototype**.

Do not claim:
- Clinical readiness or suitability for real amputees.
- Independent control of every finger from the current PhysioNet data.
- Walking control from foot imagery alone.
- Better accuracy or lower latency without a matched benchmark.
- Real-time performance from offline, cue-aligned replay.

The strongest competition contribution is a reproducible comparison of hierarchical multi-limb decoding, participant adaptation, low-latency streaming, and confidence-aware simulated prosthesis control, with explicit evidence of both performance and failure cases.
