> **NEXUS 2026 scope note (5 December 2026):** The registered contest project remains the confidence-aware SafetyGate for an assistive mobile robot. This document describes a supplementary research direction. It is not the primary NEXUS Round 2 scope and must not replace the registered project unless the organizer has given written approval for a major scope change.

# NeuroSafe Hands-First Hybrid Architecture

## Status

Approved hands-first research architecture. The repository contains a deterministic bilateral whole-hand kinematic core with coupled grasp synergy and SafetyGate-output mapping. A software-only 3D bilateral upper-limb view is now available in Robotics Studio. Live BCI and hardware control are not implemented. Independent finger decoding remains deferred.

## 1. End-to-end flow

Recorded EEG
-> signal validation and quality assessment
-> causal preprocessing
-> movement/rest gate
-> bilateral hand-intent decoder
-> confidence-aware SafetyGate
-> semantic hand-action interface
-> local joint trajectory controller
-> bilateral virtual-hand digital twin
-> timestamped audit log

A separate MOVING2024 experiment may later add right-hand open/close and right-wrist rotation. It must remain a separate dataset-specific decoder.

Each stage returns a typed result with a timestamp, source window, model version where applicable, and a reason code. A failed stage must not silently fall through to actuation.

## 2. Suggested component boundaries

| Component | Responsibility | Output |
|---|---|---|
| EEGSource | Recorded-file replay first; live device adapter later | Timestamped EEG chunks |
| SignalValidator | Channel, sampling, finite-value, stale-data, and quality checks | Valid signal window or invalid reason |
| CausalPreprocessor | Stateful filters, reference, channel selection, normalization | Model-ready window |
| IntentGate | Rest versus movement candidate | HOLD or movement candidate |
| HandIntentDecoder | MILimbEEG left-hand close, right-hand close, and rest | CLOSE_LEFT_HAND, CLOSE_RIGHT_HAND, HOLD |
| MovementPrimitiveDecoder | Separate MOVING2024 right-hand open/close and wrist-rotation experiment | RIGHT_HAND_OPEN_CLOSE or RIGHT_WRIST_ROTATION |
| SafetyGate | Confidence, freshness, quality, transition, and emergency-stop policy | EXECUTE, RESTRICT, SAFE_STOP |
| HandActionMapper | Maps an approved semantic action to a predefined whole-hand pose | Target joint configuration |
| JointController | Interpolation, angle/velocity/acceleration limits, coupled grasp synergy | Bounded joint trajectory |
| HandDigitalTwin | Renders both hands and joint state | Current simulated pose |
| TrialLogger | Records every input, prediction, decision, target, and result | Reproducible event log |

The decoder must not set motor torque or directly mutate arbitrary joint values. The joint controller owns all motion limits.

## 3. Semantic action contract

Initial action vocabulary:

- HOLD
- CLOSE_LEFT_HAND
- CLOSE_RIGHT_HAND
- RIGHT_HAND_OPEN_CLOSE (MOVING2024 only)
- RIGHT_WRIST_ROTATION (MOVING2024 only)
- UNCERTAIN
- SIGNAL_INVALID

The default open-hand pose is a simulator starting state. A REST/HOLD prediction keeps the current safe pose; it must not automatically open or close the hand.

An action must include:
- action name
- selected hand, if applicable
- model score and calibration metadata
- source recording/session/trial/window identifiers
- prediction timestamp and age
- signal-quality state
- model and preprocessing version

Do not accept a movement action if required metadata is missing or stale.

### Dataset-to-action boundary

- MILimbEEG supports motor-imagery labels for rest, left-hand closing, and right-hand closing. The first bilateral decoder uses these three classes only.
- PhysioNet and BCI Competition IV-2a remain separate hand-laterality benchmarks; do not merge their recordings into the MILimbEEG training set.
- MOVING2024 supports right-hand open/close and wrist rotation. It does not validate the same detailed gestures for the left hand.
- The current milestone does not decode finger identity, independent finger movement, or finger tapping.
- The visual hand may contain five fingers, but the controller moves them together through a predefined whole-hand grasp synergy.

## 4. Hybrid-control responsibilities

### EEG side

The EEG model identifies a high-level hand intent or a supported movement primitive. The first classifier is discrete: rest, close left hand, or close right hand. MOVING2024 movement classes are evaluated separately.

### Local motion side

The local controller:
- chooses a predefined whole-hand target pose;
- interpolates smoothly from the current pose;
- clamps all joints to their configured simulation limits;
- limits velocity and acceleration;
- checks self-collision and invalid joint combinations;
- moves the fingers together as a coupled grasp synergy;
- holds the last safe pose when the gate rejects an action.

This separation allows the decoder to be evaluated independently of the renderer and prevents noisy class scores from becoming direct joint commands.

## 5. Data modes

### Offline analysis

Use dataset recordings for reproducible participant-disjoint evaluation. Label results as offline.

### Streaming replay

Use chronological chunks, causal filters, persistent filter state, and a ring buffer. This is the first latency-validation mode.

### Live acquisition

A later adapter must document device model, montage, sampling rate, channel names, timestamp source, buffering, dropped samples, and signal-quality tests. Do not assume a live device is available.

## 6. Safety-state semantics

- EXECUTE: allow the approved bounded target transition.
- RESTRICT: apply the configured reduced range/speed or constrained target.
- SAFE_STOP: cancel the pending transition and hold the last safe pose.
- EMERGENCY_STOP: latched state; no new action until deliberate re-arm.

A rest prediction, an uncertain prediction, an invalid signal, and an emergency stop are distinct events and must have distinct log reasons.

## 7. Test boundaries

Unit tests:
- label mapping for each dataset;
- signal-quality and stale-window rejection;
- preprocessing state continuity;
- action schema validation;
- SafetyGate decision mapping;
- joint angle, velocity, acceleration, and collision constraints;
- coupled grasp-synergy limits;
- deterministic trajectory interpolation.

Integration tests:
- recorded EEG replay through every pipeline stage;
- no movement when the gate returns SAFE_STOP;
- correct left/right hand intent on supported trials;
- all outputs include timestamps and provenance;
- replay is deterministic for a fixed recording and configuration.

Research tests:
- participant/session leakage prevention;
- calibration only on allowed data;
- model comparisons on identical folds;
- latency and jitter measured end-to-end;
- false movement during rest and wrong-hand actions reported;
- failure cases retained in reports.

## 8. Implementation order

1. Freeze the existing PhysioNet and SafetyGate baseline.
2. Implement and test the MILimbEEG participant-selective data adapter.
3. Evaluate rest, left-hand closing, and right-hand closing with participant-disjoint folds.
4. Validate the 3D Robotics Studio replay against recorded hand-level EEG prediction outputs while keeping simulator-only finger demonstrations separate from EEG inference.
5. Integrate SafetyGate and local joint limits.
6. Add MOVING2024 right-hand open/close and wrist-rotation evaluation as a separate experiment.
7. Connect recorded-EEG streaming replay and measure end-to-end latency.
8. Add live acquisition only after replay tests pass.

Do not begin with live EEG, paid cloud storage, or hardware actuation. The first integrated milestone is reproducible recorded-EEG replay controlling virtual hands only.
