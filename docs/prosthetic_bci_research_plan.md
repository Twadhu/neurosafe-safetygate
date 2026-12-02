# NeuroSafe: Hands-First Hybrid EEG Prosthesis Research Plan

## 1. Approved project decisions

This plan supersedes the earlier four-limb direction. The approved scope is:

- **Initial effector scope:** left and right prosthetic hands only.
- **Control method:** hybrid EEG intent decoding plus a local joint-motion controller.
- **Optimization priority:** balance classification quality, end-to-end latency, and movement stability.
- **Future extension:** lower-limb prostheses remain a later phase. Do not implement or benchmark leg control as part of the initial hands-first milestone.

The current robot, ROS 2, Gazebo, and steering experiments remain historical software-validation references. Preserve their code and tests while making the bilateral hand simulator the planned primary demonstrator. Do not claim that the hand simulator or new hand decoder is implemented until it exists and passes tests.

## 2. Research question and hypothesis

**Research question**

> Can a hierarchical EEG decoder identify intended hand selection and hand-movement primitives, then translate those intentions into smooth, constrained movements of a bilateral virtual prosthesis, while maintaining a measurable balance between accuracy, end-to-end response time, and command stability?

**Working hypothesis**

A hierarchical decoder with a separate signal-quality gate, hand/effector selection, and gesture classification, followed by a deterministic joint controller and confidence-aware SafetyGate, may provide a more reliable and interpretable virtual-hand control pipeline than a single flat classifier directly mapped to actuator commands.

This is a hypothesis to test, not a result already established.

## 3. Scope and movement vocabulary

### 3.1 Initial control vocabulary

Build the first demonstrator around the following staged movement set:

| Stage | Intent or movement | Initial representation |
|---|---|---|
| 1 | No movement / rest | HOLD |
| 1 | Select left hand | Effector selection |
| 1 | Select right hand | Effector selection |
| 2 | Open hand | Discrete movement primitive |
| 2 | Close hand / grasp pose | Discrete movement primitive |
| 2 | Wrist rotation | Discrete movement primitive |
| 3 | Finger tapping | Discrete movement primitive |
| 3 | Thumb, index, middle, little finger | One-at-a-time finger imagery; dataset-supported classes only |
| 4 | Smooth finger and wrist trajectories | Continuous targets only where synchronized kinematic labels support them |

Do not imply that all these movements are decoded from one dataset. The vocabulary is the target interface; each model capability must be linked to a dataset and separately evaluated.

### 3.2 Bilateral simulation versus bilateral evidence

The virtual model should contain left and right prosthetic hands from the start. However, the available detailed MOVING2024 task is right-hand only. Use datasets with left/right hand imagery to evaluate laterality, and use MOVING2024 for the specific right-hand gesture and glove-kinematic experiments it supports.

A mirrored left-hand animation may be used as a clearly labelled visualization placeholder, but it must not be presented as a validated left-hand gesture decoder. A claim of bilateral detailed gesture control requires left-hand training/evaluation evidence or a new left-hand recording protocol.

### 3.3 Finger-control boundary

The CMU individual-finger EEG-BCI dataset supplies four right-hand finger classes: thumb, index, middle, and pinky. It supports one-finger-at-a-time imagery and execution experiments, including real-time robotic feedback in the original study. It does not include a ring-finger class, and its cue labels do not automatically provide continuous joint angles for every finger.

Start with one finger at a time. Map a recognized finger class to a predefined, bounded virtual finger movement. Use the separate NEMAR five-finger imagery dataset only as a distinct experiment for ring-finger coverage. Treat simultaneous multi-finger control as a later multi-label task requiring suitable recordings and evaluation.

## 4. Dataset strategy and scientific boundaries

Use dataset-specific experiments and adapters. Do not concatenate unrelated protocols into one label space.

| Dataset | Priority | Valid initial use | Important limitation |
|---|---|---|---|
| PhysioNet EEGMMIDB | Core baseline | Rest and imagined left/right unilateral fist movement in the appropriate runs | Run-dependent T1/T2 meanings; no individual finger or continuous hand-joint labels |
| BCI Competition IV-2a / BNCI 2014-001 | Core laterality benchmark | Left hand, right hand, feet, tongue imagery; use hand classes for hand selection | Does not provide individual finger control |
| MOVING2024 | Primary detailed-hand dataset | Right-hand open/close, wrist rotation, finger tapping, with synchronized Virtual Glove kinematics | 11 healthy participants, one session, fixed action order; right hand only |
| CMU individual-finger EEG-BCI (Ding et al., 2025) | Primary fine-finger dataset | Right-hand thumb, index, middle, pinky; MI and ME; 21 selected participants; 128 channels at 1024 Hz | No ring finger; right hand only; large 502.77 GB download; CC BY-NC 4.0 non-commercial license |
| Finger Motor Imagery / NEMAR on008446 | Secondary finger experiment | Five cue classes: thumb, index, middle, ring, little finger | Different protocol; finger imagery classification is not continuous joint control or simultaneous independent actuation |
| MILimbEEG | Optional external robustness study | Left/right hand closing and a small exploratory clinical subgroup analysis | Only two amputee participants are listed; not enough for a general amputee-performance claim |

### 4.1 Dataset-specific rules

**PhysioNet EEGMMIDB**
- Use the appropriate imagined unilateral fist runs for left/right hand decoding.
- Keep run context in every label and trial record.
- Do not merge bilateral both-fists or both-feet runs into the same unilateral left/right label mapping.
- Retain the existing 10-participant pilot as a reproducible baseline, not as proof of broad generalization.
- Expand subject coverage only after the loader, event mapping, and fold logic are verified.

**BCI Competition IV-2a**
- Use left-hand and right-hand imagery as a separate laterality benchmark.
- Keep feet and tongue classes in the four-class experiment when reproducing the full benchmark.
- Report the hand-only subset separately if the task is reduced to left versus right hand.

**CMU individual-finger EEG-BCI dataset (Ding et al., 2025)**
- Use the Figshare version 2 dataset for individual-finger motor imagery and movement-execution experiments.
- The study reports 21 right-handed, able-bodied participants who completed the main study. Sixteen participants completed additional sessions.
- The acquisition used 128-channel EEG at 1024 Hz. The public dataset is approximately 502.77 GB and is licensed CC BY-NC 4.0.
- The four finger labels are thumb, index, middle, and pinky. There is no ring-finger label in this dataset.
- Keep MI and ME data separate. Use MI as the primary intention-decoding task and ME as a separate comparison condition.
- The study's 21 participants were selected after screening; its reported online results are not a cross-participant baseline for NeuroSafe.
- Do not commit the dataset to GitHub. Do not use it commercially without permission or a suitable separate license.
- Dataset: https://doi.org/10.1184/R1/29104040
- Paper: https://doi.org/10.1038/s41467-025-61064-x

**MOVING2024**
- Treat motor-imagery and motor-execution segments as distinct conditions.
- Use motor-imagery epochs for EEG intent-decoding experiments.
- Use synchronized Virtual Glove kinematics as continuous movement targets only after verifying timestamps, coordinate definitions, missing samples, and alignment with EEG.
- Report motor-execution results separately; do not mix them into the imagery test set.
- Account for the fixed movement order and class imbalance. Random trial-level splitting alone does not remove order confounding.
- Do not claim left-hand coverage from this right-hand dataset.

**Finger Motor Imagery**
- Validate event markers for all five finger classes before training.
- Compare random and sequential cue-order blocks.
- Test whether performance transfers between cue-order conditions and participants.
- Treat one-finger-at-a-time classification as the initial task.
- Do not infer continuous finger angles from cue labels.

**MILimbEEG**
- Keep as optional evidence for robustness and future clinical relevance.
- Report the amputee subgroup separately and explicitly as exploratory because the listed subgroup is only two participants.
- Do not claim representative clinical validation.

### 4.2 Data acceptance checklist

Before any dataset enters model training:
1. Pin the exact dataset version and record its DOI, license, and citation.
2. Inspect BIDS metadata, participant/session files, event markers, and channel types.
3. Verify sampling frequency, channel order, units, reference, and missing-channel handling.
4. Count trials by participant, session, condition, and class.
5. Verify that cue timing and EEG windows do not overlap adjacent trials or cross annotation boundaries.
6. For glove data, verify synchronization and kinematic units before using regression targets.
7. Save a machine-readable dataset manifest and loader validation report.
8. Record exclusions with reasons; never silently drop participants or trials.

## 5. Hybrid system architecture

The system must separate neural decoding from joint actuation.

### Stage A: EEG ingestion and quality control

- Accept recorded EEG first; add a live acquisition adapter later.
- Validate sample continuity, channel count, sampling rate, finite values, and signal quality.
- Detect missing, stale, saturated, or severely noisy windows.
- Return a structured quality state with reason codes.
- If quality is insufficient, send no movement command.

### Stage B: causal preprocessing

The existing offline benchmark uses retrospective filtering. Do not reuse zero-phase filtering unchanged in a live stream.

The streaming path must use:
- Causal/stateful filters.
- Preserved filter state across chunks.
- A ring buffer for incoming samples.
- Explicit channel selection and reference handling.
- Reproducible normalization fitted only on training data or approved calibration data.
- Logged preprocessing configuration and software version.

Offline and streaming pipelines must be tested separately. Their results must not be reported as interchangeable.

### Stage C: intent and rest gate

First determine whether a movement command is present.

Possible outputs:
- REST / HOLD
- MOVEMENT_CANDIDATE
- SIGNAL_INVALID

A public dataset's rest interval is a labelled rest condition, not proof that a participant consciously intended to stop. Use precise language in analysis and reports.

### Stage D: hand selection

For datasets that support it, decode:
- LEFT_HAND
- RIGHT_HAND
- UNCERTAIN

Keep hand selection separate from gesture recognition so that errors can be traced to the correct stage.

### Stage E: gesture decoder

Decode only movement primitives supported by the relevant training data:
- OPEN_HAND
- CLOSE_HAND
- WRIST_ROTATION
- FINGER_TAP
- FINGER_SELECT, with one of five finger identities where supported

The gesture decoder should return a semantic action, score, model/version identifier, and supporting window metadata. Do not output motor torque.

### Stage F: confidence-aware SafetyGate

Place the existing SafetyGate between the decoded action and the virtual joint controller.

Map decisions to the hand simulator as follows:
- **EXECUTE:** accept a valid action and pass its safe target to the joint controller.
- **RESTRICT:** constrain movement range, speed, or allowed pose according to the configured policy.
- **SAFE_STOP:** cancel the pending transition and hold the last safe virtual pose.
- Emergency stop is a latched state requiring deliberate re-arm. It is not equivalent to an ordinary rest label.

The gate must also reject invalid, stale, low-quality, or unstable predictions. A model score is not a calibrated probability unless calibration is measured on held-out data.

### Stage G: local joint-motion controller

The local controller converts a semantic action into bounded joint targets and smooth trajectories.

Responsibilities:
- Interpolate between current and target joint positions.
- Enforce joint-angle limits.
- Enforce angular velocity and acceleration limits.
- Prevent invalid combinations and self-collision.
- Support deterministic open, close, finger-tap, and wrist poses.
- Hold the last safe pose on SAFE_STOP.
- Log target pose, actual simulated pose, and gate decision.

For continuous kinematic prediction, use a separate model and experiment trained only on verified synchronized Virtual Glove targets. Do not make continuous regression a prerequisite for the first working hand demonstrator.

## 6. Bilateral virtual-hand digital twin

The primary visualization should be a realistic articulated pair of prosthetic hands, not the differential-drive robot.

### 6.1 Required anatomy and articulation

Each hand should contain:
- Thumb with opposition-capable articulation.
- Index finger.
- Middle finger.
- Ring finger.
- Little finger.
- Wrist rotation and flexion/extension.

The digital twin models all five fingers, but the CMU individual-finger dataset labels only thumb, index, middle, and pinky of the dominant right hand. Ring-finger EEG control and detailed left-hand gesture decoding require separate supporting data; an animated ring finger is not evidence of a decoded ring-finger command.

Each finger should expose configurable joints and safe ranges. The simulator should support:
- Open-hand pose.
- Closed-hand pose.
- A controlled grasp pose.
- One-finger-at-a-time movement.
- Finger-tap animation.
- Wrist rotation.

The grasp pose is initially a predefined simulator target, not a claim that EEG decoded an object's weight, shape, or grasp force.

### 6.2 Simulation interaction

Display:
- Both hands simultaneously.
- The selected hand.
- Current recognized intent.
- Gesture label and score.
- Signal-quality state.
- SafetyGate decision and reason.
- Target and current joint positions.
- End-to-end latency and command stability.
- A visible HOLD / SAFE_STOP state.

The initial simulator may use a predefined grasp object for functional demonstrations, but object interaction success must be measured separately from EEG classification accuracy.

## 7. Model comparison and participant adaptation

Use the same dataset-specific folds and evaluation windows for every model.

### Candidate models

1. **Existing baseline:** log-bandpower plus logistic regression.
2. **FBCSP + shrinkage LDA:** established spatial-filtering baseline.
3. **Riemannian approach:** covariance/tangent-space features with a lightweight classifier.
4. **EEGNet or compact temporal-spatial network:** a small neural model suited to EEG.

Do not assume the deep model is best. Keep the simplest model that meets the predeclared performance and latency requirements.

### Evaluation settings

- Cross-participant: the held-out participant is absent from fitting and model selection.
- Cross-session: train/calibrate on one session and evaluate on a separate session where the dataset supports this.
- Personal calibration: measure the benefit of a short, declared calibration phase.
- Cue-order transfer: especially for finger imagery and MOVING2024, test whether performance survives a change in cue sequence or block order.

### Leakage prevention

- Split by participant/session before extracting overlapping windows.
- Keep all windows from one trial in one split.
- Fit scaling, feature selection, spatial filters, calibration, and thresholds only within training/validation folds.
- Never use the final test set to choose a model, threshold, or preprocessing parameter.
- Report per-participant results and participant-level variability.
- Preserve reproducible fold assignments and random seeds.

## 8. Balance accuracy, speed, and stability

The project's priority is a measured balance, not maximum accuracy in isolation or the fastest possible prediction.

### 8.1 Window and update benchmark

Evaluate multiple candidate EEG window lengths, for example:
- 0.5 seconds
- 1.0 second
- 1.5 seconds

Evaluate overlapping update intervals, for example 100 ms and 200 ms, if supported by the acquisition and compute setup.

These are experiment settings, not promised response times. Record actual latency on the target computer.

### 8.2 Required measures

| Dimension | Measures |
|---|---|
| Recognition | Balanced accuracy, macro-F1, per-class precision/recall, confusion matrix |
| Selective control | Coverage, false movement during rest, wrong-hand selection, wrong-gesture rate, false rejection |
| Calibration | ECE, Brier score, reliability plot |
| Speed | Median and 95th-percentile inference time and end-to-end latency |
| Stability | Unwanted action switches, jitter, command reversals, time to stable output |
| Function | Correct open/close, finger-target success, wrist-target completion, grasp/release success |
| Generalization | Cross-participant and cross-session performance gaps |
| Usability proxy | Calibration duration, number of calibration trials, rest false activations per minute |

### 8.3 Model-selection rule

- Establish a latency budget on the actual development computer before the final benchmark.
- Choose confidence thresholds using validation data only.
- Compare models on an accuracy-latency-stability Pareto frontier.
- Select an operating point that meets the predeclared safety and latency constraints while retaining the strongest validated recognition performance.
- Report all test-set outcomes, including missed targets and trade-offs.
- Do not invent one weighted score after seeing the test results.

## 9. Real-time replay and later live acquisition

The first real-time milestone is recorded-EEG streaming replay, not live human control.

1. Read a held-out recording in chronological chunks.
2. Feed samples into the causal preprocessing pipeline.
3. Update the ring buffer and inference window.
4. Run intent, hand-selection, and gesture stages.
5. Apply temporal stabilization and SafetyGate.
6. Send the approved semantic action to the virtual hand controller.
7. Record timestamps at input, inference, gate, and rendered-action boundaries.

Measure end-to-end latency, not only classifier execution time.

Live EEG acquisition is a later integration milestone. It requires a compatible device, documented channel montage, permissions, hardware timestamp handling, and separate signal-quality validation. No physical prosthesis is controlled by this plan.

## 10. Research evaluation and evidence for competition

The competition demonstration should show the complete path from recorded EEG to the virtual hands, with a transparent audit trail.

Required evidence:
- Reproducible baseline and model-comparison results.
- Participant-disjoint test results.
- Cross-session results where available.
- Confusion matrices for hand selection and gestures.
- Accuracy-latency plots for tested window settings.
- False activation and command-stability measurements.
- Examples of correct actions, wrong predictions, and safe rejections.
- Virtual-hand task success results reported separately from classifier metrics.
- Dataset manifest, exact versions, citations, and preprocessing configuration.
- Automated tests for data loading, label mapping, leakage boundaries, SafetyGate decisions, joint constraints, and replay determinism.

Do not use a visually impressive animation as a substitute for measured decoding performance.

## 11. Implementation phases and exit criteria

### Phase 0: freeze and document the baseline
- Preserve current robot and EEG benchmark code.
- Record the exact existing baseline commit and test results.
- Mark the bilateral hand work as planned until implemented.

**Exit:** baseline can still be reproduced and existing tests remain green.

### Phase 1: dataset audit and loaders
- Implement independent adapters for PhysioNet, BCI IV-2a, MOVING2024, and finger imagery.
- Produce a validated dataset manifest and event-count report.
- Keep each dataset's label vocabulary separate.

**Exit:** loader tests verify channels, sampling rates, events, participants, sessions, and expected trial counts.

### Phase 2: hand-selection baseline
- Evaluate left/right hand imagery using PhysioNet and BCI IV-2a separately.
- Add rest/abstention handling.
- Report participant-disjoint results.

**Exit:** a reproducible hand-selection report with confusion matrix, false activations, and per-participant results.

### Phase 3: gesture and finger experiments
- Evaluate open/close, wrist rotation, and finger tapping on MOVING2024 motor-imagery segments.
- Evaluate 2-, 3-, and 4-class individual-finger decoding on the CMU dataset, using the published class subsets: thumb/pinky; thumb/index/pinky; and thumb/index/middle/pinky.
- Keep MI and ME data separate, and reproduce the subject-specific fine-tuning setup only as a separate within-participant experiment.
- Use NEMAR on008446 as a distinct five-finger imagery experiment if ring-finger coverage is needed.
- Test session transfer, participant transfer, and the effect of calibration.

**Exit:** independent reports for each movement family, with no unsupported class or trajectory claims.

### Phase 4: hybrid bilateral hand digital twin
- Implement both articulated virtual hands.
- Add semantic action interface and deterministic joint controller.
- Connect SafetyGate to the virtual joints.
- Add audit panel and replay controls.

**Exit:** replayed semantic actions move the correct virtual hand, joint constraints hold, and every rejection is logged.

### Phase 5: streaming replay and balance benchmark
- Add causal preprocessing and ring-buffer inference.
- Benchmark window lengths and update intervals.
- Compare candidate models on identical folds.
- Measure latency, accuracy, false activations, and jitter.

**Exit:** a documented operating point selected on validation data and reported on untouched test data.

### Phase 6: integrated research demonstration
- Run held-out EEG recordings through the full pipeline.
- Demonstrate open/close, wrist, and supported finger actions.
- Show uncertain predictions being restricted or safely stopped.
- Publish the full reproducibility bundle.

**Exit:** repeatable end-to-end demonstration with no hidden manual intervention in the decision path.

### Phase 7: optional clinical relevance and lower limbs
- Review whether an ethically approved study with people with limb loss is feasible.
- Expand to lower limbs only after the hand-first architecture and evaluation are stable.
- Treat lower-limb data and models as a separate research workstream.

## 12. Claims and safety policy

Until the relevant experiments are completed, describe NeuroSafe as an **EEG-driven bilateral virtual prosthetic-hand research prototype**.

Do not claim:
- Clinical readiness or suitability for unsupervised use by amputees.
- Independent simultaneous control of all five fingers from the current datasets.
- Continuous joint-angle control from class-only imagery labels.
- Validated detailed left-hand gestures based only on right-hand MOVING2024 recordings.
- Better accuracy or lower latency without matched test results.
- Real-time performance from offline cue-aligned replay.

The planned contribution is a reproducible, hierarchical, hybrid EEG-to-virtual-hand control pipeline that measures the trade-off between recognition, response time, and movement stability, and makes failures and safety rejections visible.
