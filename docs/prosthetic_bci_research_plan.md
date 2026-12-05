> **NEXUS 2026 scope note (5 December 2026):** The registered contest project remains the confidence-aware SafetyGate for an assistive mobile robot. This document describes a supplementary research direction. It is not the primary NEXUS Round 2 scope and must not replace the registered project unless the organizer has given written approval for a major scope change.

# NeuroSafe: Hands-First Hybrid EEG Prosthesis Research Plan

## 1. Approved project decisions

This plan supersedes the earlier four-limb direction. The approved scope is:

- **Initial effector scope:** left and right prosthetic hands only.
- **Control method:** hybrid EEG intent decoding plus a local joint-motion controller.
- **Optimization priority:** balance classification quality, end-to-end latency, and movement stability.
- **Future extension:** lower-limb prostheses remain a later phase. Do not implement or benchmark leg control as part of the initial hands-first milestone.

The current robot, ROS 2, Gazebo, and steering experiments remain preserved software-validation references. The bilateral hand simulator is now the primary demonstrator. A deterministic whole-hand kinematic core, MILimbEEG evaluation pipeline, and software-only 3D bilateral upper-limb Robotics Studio are implemented. Further real-data validation and a continuous recorded-EEG-to-hand protocol remain pending.

### Current implementation status in the research branch

| Area | Current state | Evidence boundary |
|---|---|---|
| PhysioNet EEG baseline | Existing | The committed result remains a 10-participant pilot |
| BCI IV-2a hand-selection adapter | Implemented in code | Real GDF evaluation still needs to be run |
| MILimbEEG hand-intent loader and evaluator | Implemented in code | Automated tests use synthetic MNE data; no real MILimbEEG result is claimed yet |
| SafetyGate mapping for hand predictions | Implemented in the evaluation path | Requires evaluation on real held-out participant data |
| Bilateral whole-hand kinematic core | Implemented in code | Unit tests cover coupled grasp motion, restricted speed, HOLD, and SAFE_STOP |
| Rendered 3D bilateral upper limbs | Implemented in Robotics Studio | Kinematic visualization only; no physical or biomechanical validation |
| MOVING2024 open/close and wrist decoder | Not yet implemented | Separate right-hand experiment |
| Streaming replay and live EEG | Not yet implemented | Later phase; no physical hardware control |

## 2. Research question and hypothesis

**Research question**

> Can a hierarchical EEG decoder identify intended hand selection and hand-movement primitives, then translate those intentions into smooth, constrained movements of a bilateral virtual prosthesis, while maintaining a measurable balance between accuracy, end-to-end response time, and command stability?

**Working hypothesis**

A hierarchical decoder with a separate signal-quality gate, hand/effector selection, and gesture classification, followed by a deterministic joint controller and confidence-aware SafetyGate, may provide a more reliable and interpretable virtual-hand control pipeline than a single flat classifier directly mapped to actuator commands.

This is a hypothesis to test, not a result already established.

## 3. Scope and movement vocabulary

### 3.1 First demonstrator: hand-level control only

The first demonstrator controls two virtual prosthetic hands using a small, evidence-backed action set.

| Stage | Intent or movement | Evidence and representation |
|---|---|---|
| 1 | No movement / rest | `HOLD`; never treat rest as an open-hand command |
| 1 | Close left hand | `CLOSE_LEFT_HAND`; MILimbEEG motor-imagery class |
| 1 | Close right hand | `CLOSE_RIGHT_HAND`; MILimbEEG motor-imagery class |
| 2 | Right-hand open/close movement | `RIGHT_HAND_OPEN_CLOSE`; MOVING2024 class, right hand only |
| 2 | Right-wrist rotation | `RIGHT_WRIST_ROTATION`; MOVING2024 class, right hand only |
| Deferred | Independent finger selection or tapping | Outside the current milestone |
| Deferred | Continuous finger/joint-angle decoding | Outside the current milestone |

The EEG-driven hand controller moves the fingers together through a predefined whole-hand grasp synergy and does not decode separate finger commands. Robotics Studio also accepts explicitly authored simulator-only finger demonstration events. Those demonstration events are not EEG classes. The default open pose is a simulator starting state; a REST/HOLD prediction must keep the current safe pose rather than automatically opening or closing the hand.

Do not imply that one dataset supports every action. Each decoder output must be tied to the dataset and condition that actually support it.

### 3.2 Bilateral simulation versus bilateral evidence

The digital twin contains left and right hands. MILimbEEG supplies separate left-hand-closing and right-hand-closing imagery classes, so it is the primary source for bilateral hand-closing experiments. MOVING2024 supplies open/close and wrist-rotation imagery for the right hand only.

Do not mirror a right-hand MOVING2024 prediction and describe it as validated left-hand gesture decoding. The left hand may display a mirrored pose for visualization, but only the left-hand-closing action from MILimbEEG is supported by the current bilateral dataset plan.

### 3.3 Finger-control boundary

Independent finger decoding is deliberately deferred. The CMU individual-finger dataset is approximately 502.77 GB and is licensed CC BY-NC 4.0. The five-finger NEMAR imagery dataset is also outside the current milestone. Neither dataset is required to establish the first bilateral hand-level research result.

Do not download the CMU dataset, add finger-specific model code, or spend cloud credit on finger experiments during this phase. Reconsider finger control only after the hand-level pipeline has reproducible results and a clear research reason to expand.

## 4. Dataset strategy and scientific boundaries

Use dataset-specific experiments and adapters. Do not concatenate unrelated protocols into one unsupported label space.

| Dataset | Priority | Valid use in this project | Important limitation |
|---|---|---|---|
| MILimbEEG / NEMAR nm000328 | Primary bilateral hand-intent dataset | Rest, left-hand closing, and right-hand closing motor imagery | 60 participants, 16 dry EEG channels, 125 Hz; only two participants are listed as amputees, so this is not clinical validation |
| PhysioNet EEGMMIDB | Existing core baseline | Rest and imagined left/right unilateral fist movement in the appropriate runs | Existing NeuroSafe result is a 10-participant pilot; run-dependent event meanings |
| BCI Competition IV-2a / BNCI 2014-001 | Independent laterality benchmark | Left-hand and right-hand imagery; full four-class reproduction where required | 9 participants, 22 EEG plus 3 EOG channels, 250 Hz |
| MOVING2024 | Secondary hand-movement dataset | Right-hand open/close and wrist-rotation imagery; synchronized glove data for later kinematic analysis | 11 healthy participants, one session, fixed action order; right hand only |
| CMU individual-finger EEG-BCI | Deferred | No use in the current milestone | Approximately 502.77 GB; CC BY-NC 4.0; finger-level and right-hand only |
| Finger Motor Imagery / NEMAR on008446 | Deferred | No use in the current milestone | Separate five-finger protocol; not required for hand-level control |

### 4.1 Dataset-specific rules

**MILimbEEG / NEMAR nm000328**
- Use the NEMAR dataset version v1.0.0 and record its DOI, license, and citation.
- The dataset contains 60 participants, 16 dry EEG channels, 125 Hz sampling, and 4-second trials. The NEMAR record reports approximately 1.10 GB for the complete dataset; its download page also offers a smaller archive and participant-selective access.
- Use motor-imagery recordings only for the first intention decoder. Do not mix motor execution and motor imagery.
- The first classifier uses only `rest`, `clh` (left-hand closing), and `crh` (right-hand closing). Exclude foot classes and the initial eyes-open baseline from this classifier.
- Use MOABB 1.7.2 or later and pass only the participant IDs needed for each experiment. The current MOABB adapter may fetch the complete approximately 0.5 GB compressed source archive on the first run; it then loads only the requested participants and reuses the local cache under `.cache/milimbeeg/`, which is ignored by Git.
- Split by participant before model fitting, threshold selection, or window generation. Keep every trial and all derived windows from one participant in the same fold.
- The NEMAR metadata lists only two participants with amputations. Any analysis of them is exploratory and cannot support a general amputee-performance claim.
- Dataset: https://www.nemar.org/dataset/nm000328
- Dataset DOI: https://doi.org/10.82901/nemar.nm000328
- Original paper: https://doi.org/10.1016/j.dib.2023.109540
- License: CC BY 4.0.

**PhysioNet EEGMMIDB**
- Use the appropriate imagined unilateral fist runs for left/right hand decoding.
- Keep run context in every label and trial record.
- Do not merge bilateral both-fists or both-feet runs into the same unilateral left/right label mapping.
- Retain the existing 10-participant pilot as a reproducible baseline, not as proof of broad generalization.
- Expand subject coverage only after the loader, event mapping, and fold logic are verified.
- Dataset: https://physionet.org/content/eegmmidb/1.0.0/

**BCI Competition IV-2a**
- Use the labelled training-session files A01T.gdf through A09T.gdf for the current supervised hand-selection benchmark.
- Event 769 is left hand and 770 is right hand. Feet (771) and tongue (772) are excluded from the binary hand-only experiment.
- Event 1023 marks a rejected trial. Record exclusions and their reasons.
- Do not use the unlabelled evaluation-session files for supervised fitting or scoring.
- Official download: https://www.bbci.de/competition/iv/download/
- Dataset description: https://www.bbci.de/competition/IV/desc_2a.pdf

**MOVING2024**
- Use motor-imagery epochs for intent decoding and keep motor-execution epochs separate.
- The current milestone uses only the right-hand open/close and wrist-rotation classes. Finger tapping is excluded from the hand-level milestone.
- The dataset has 11 healthy participants, 32 dry EEG channels at 500 Hz, and synchronized Virtual Glove hand-kinematic tracking.
- Use synchronized glove kinematics as continuous movement targets only after verifying timestamps, coordinate definitions, units, missing samples, and alignment with EEG.
- The action order is fixed within blocks. Random trial-level splitting alone does not remove order confounding.
- Do not claim left-hand open/close or wrist-rotation decoding from this right-hand dataset.
- Dataset: https://www.nemar.org/dataset/nm000293
- Original paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11359383/
- License: CC BY 4.0.

**Deferred finger datasets**
- CMU individual-finger EEG-BCI and NEMAR on008446 are research options for a later phase only.
- Do not download, cache, train, or benchmark these datasets as part of the current hands-only milestone.
- Do not add finger-specific action labels to the active decoder until a separate scope decision is made.

### 4.2 Data acceptance checklist

Before any dataset enters model training:
1. Pin the exact dataset version and record its DOI, license, and citation.
2. Inspect participant/session metadata, event markers, and channel types.
3. Verify sampling frequency, channel order, units, reference, and missing-channel handling.
4. Count trials by participant, session, condition, and class.
5. Verify that cue timing and EEG windows do not overlap adjacent trials or cross annotation boundaries.
6. For glove data, verify synchronization and kinematic units before using movement targets.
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

Decode only hand-level movement primitives supported by the relevant training data:
- HOLD
- CLOSE_LEFT_HAND
- CLOSE_RIGHT_HAND
- RIGHT_HAND_OPEN_CLOSE (MOVING2024 only)
- RIGHT_WRIST_ROTATION (MOVING2024 only)

Do not decode independent finger identities or finger-tapping commands in the current milestone.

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
- Support a predefined open starting pose, whole-hand grasp/close synergies, and the supported right-wrist rotation pose.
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

The EEG-driven control path treats the hand as one coordinated grasp synergy and does not claim finger-specific EEG decoding. The separate Robotics Studio demonstration layer can animate individual finger channels from hand-authored commands for visualization and software testing.

The simulator should support:
- Open-hand starting pose.
- Closed-hand pose.
- A controlled whole-hand grasp pose.
- Bounded wrist rotation where the dataset supports it.

For EEG-driven actions, finger joints remain coupled under the predefined grasp pose. The simulation-only command library may articulate a selected finger independently, but those commands are not inferred from the current EEG datasets.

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
- Protocol/order sensitivity: account for the fixed action sequence in MOVING2024 and test whether the evaluation design can separate class recognition from order effects.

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
| Function | Correct hand selection, whole-hand pose completion, wrist-target completion where supported |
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
- Implement and validate the MILimbEEG adapter for rest, left-hand closing, and right-hand closing.
- Preserve the existing PhysioNet and BCI IV-2a loaders as separate laterality benchmarks.
- Prepare MOVING2024 as the later right-hand movement source.
- Produce a validated dataset manifest and event-count report.

**Exit:** loader tests verify channels, sampling rates, events, participants, sessions, and expected trial counts.

### Phase 2: bilateral hand-intent baseline
- Evaluate the three MILimbEEG classes: rest, left-hand closing, and right-hand closing.
- Use participant-disjoint folds and a separate validation participant for threshold selection.
- Report wrong-hand predictions, false movement during rest, coverage, and per-participant results.
- Keep PhysioNet and BCI IV-2a as independent laterality comparisons.

**Exit:** a reproducible three-class hand-intent report with confusion matrix, false activations, wrong-hand rate, and participant-level results.

### Phase 3: supported hand-movement primitives
- Evaluate right-hand open/close and wrist rotation on MOVING2024 motor-imagery segments.
- Keep motor imagery and motor execution separate.
- Treat finger tapping as out of scope.
- Check fixed cue-order confounding and verify synchronized glove metadata before any kinematic experiment.

**Exit:** separate reports for bilateral hand closing and the supported right-hand movement primitives. No finger-specific or left-wrist claims.

### Phase 4: hybrid bilateral hand digital twin
- Keep all five fingers coupled through the predefined grasp synergy; do not add individual finger commands.
- Keep all five fingers coupled through the predefined grasp synergy; do not add individual finger commands.
- Connect the MILimbEEG output and SafetyGate result to the local joint controller.
- Add an audit panel and replay controls.

**Exit:** replayed semantic actions move the correct virtual hand, joint constraints hold, and every rejection is logged.

### Phase 5: streaming replay and balance benchmark
- Add causal preprocessing and ring-buffer inference.
- Benchmark window lengths and update intervals.
- Compare candidate models on identical folds.
- Measure latency, accuracy, false activations, and jitter.

**Exit:** a documented operating point selected on validation data and reported on untouched test data.

### Phase 6: integrated research demonstration
- Run held-out EEG recordings through the full pipeline.
- Demonstrate bilateral hand-closing intent and the separately validated right-hand open/close and wrist actions.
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
- Independent finger decoding from EEG or EEG-driven simultaneous finger control in the current milestone.
- Continuous joint-angle control from class-only imagery labels.
- Left-hand open/close or wrist-rotation decoding based only on right-hand MOVING2024 recordings.
- Better accuracy or lower latency without matched test results.
- Real-time performance from offline cue-aligned replay.

The planned contribution is a reproducible, hierarchical, hybrid EEG-to-virtual-hand control pipeline that measures the trade-off between recognition, response time, and movement stability, and makes failures and safety rejections visible.
