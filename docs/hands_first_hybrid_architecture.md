# NeuroSafe Hands-First Hybrid Architecture

## Status

Approved research architecture. This document describes the intended design. It does not claim that the components have already been implemented.

## 1. End-to-end flow

Recorded or live EEG
-> signal validation and quality assessment
-> causal preprocessing
-> movement/rest gate
-> hand selector
-> gesture classifier
-> confidence-aware SafetyGate
-> semantic action interface
-> local joint trajectory controller
-> bilateral virtual-hand digital twin
-> timestamped audit log

Each stage returns a typed result with a timestamp, source window, model version where applicable, and a reason code. A failed stage must not silently fall through to actuation.

## 2. Suggested component boundaries

| Component | Responsibility | Output |
|---|---|---|
| EEGSource | Recorded-file replay first; live device adapter later | Timestamped EEG chunks |
| SignalValidator | Channel, sampling, finite-value, stale-data, and quality checks | Valid signal window or invalid reason |
| CausalPreprocessor | Stateful filters, reference, channel selection, normalization | Model-ready window |
| IntentGate | Rest versus movement candidate | HOLD or movement candidate |
| HandSelector | Left/right hand selection where supported | LEFT_HAND, RIGHT_HAND, UNCERTAIN |
| GestureDecoder | Supported movement primitive and optional finger identity | Semantic action plus score |
| SafetyGate | Confidence, freshness, quality, transition, and emergency-stop policy | EXECUTE, RESTRICT, SAFE_STOP |
| HandActionMapper | Maps semantic action to named target pose | Target joint configuration |
| JointController | Interpolation, angle/velocity/acceleration limits | Bounded joint trajectory |
| HandDigitalTwin | Renders both hands and joint state | Current simulated pose |
| TrialLogger | Records every input, prediction, decision, target, and result | Reproducible event log |

The decoder must not set motor torque or directly mutate arbitrary joint values. The joint controller owns the motion limits.

## 3. Semantic action contract

Initial action vocabulary:

- HOLD
- SELECT_LEFT_HAND
- SELECT_RIGHT_HAND
- OPEN_HAND
- CLOSE_HAND
- WRIST_ROTATE
- FINGER_TAP
- SELECT_FINGER_THUMB
- SELECT_FINGER_INDEX
- SELECT_FINGER_MIDDLE
- SELECT_FINGER_RING
- SELECT_FINGER_LITTLE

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

- BCI Competition IV-2a supports left/right hand selection only in this initial binary experiment; it does not identify individual fingers.
- The CMU Figshare finger dataset supports right-hand thumb, index, middle, and pinky classes for MI and ME. It does not contain a ring-finger class or left-hand finger recordings.
- NEMAR on008446 is a separate five-finger imagery protocol and may be used for a distinct ring-finger experiment. Do not merge its labels with the CMU data without a documented harmonization and evaluation protocol.
- The virtual hand may render five fingers, but each decoded action must be marked as supported, simulated-only, or unavailable for the source dataset used.

## 4. Hybrid-control responsibilities

### EEG side

The EEG model identifies a high-level intent or supported movement primitive. Discrete classification is the initial target.

### Local motion side

The local controller:
- chooses the corresponding predefined pose or verified kinematic target;
- interpolates smoothly from the current pose;
- clamps each joint to its anatomical/simulation limits;
- limits velocity and acceleration;
- checks self-collision and invalid joint combinations;
- stops or holds safely when the gate rejects an action.

This separation allows the same decoder to be evaluated independently of the visual renderer and prevents noisy class scores from becoming direct joint commands.

## 5. Data modes

### Offline analysis
Use existing retrospective processing for reproducible dataset analysis. Label results as offline.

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
- label mapping per dataset and run;
- signal-quality and stale-window rejection;
- preprocessing state continuity;
- action schema validation;
- SafetyGate decision mapping;
- joint angle, velocity, acceleration, and collision constraints;
- deterministic trajectory interpolation.

Integration tests:
- recorded EEG replay through every pipeline stage;
- no movement when the gate returns SAFE_STOP;
- correct hand selected for supported laterality trials;
- all outputs include timestamps and provenance;
- replay is deterministic for a fixed recording and configuration.

Research tests:
- participant/session leakage prevention;
- calibration only on allowed data;
- model comparisons on identical folds;
- latency and jitter measured end-to-end;
- failure cases retained in reports.

## 8. Implementation order

1. Define typed signal, prediction, semantic-action, gate-decision, and joint-state contracts.
2. Build dataset adapters and test labels.
3. Build offline decoder interfaces.
4. Build the hand digital twin with deterministic scripted actions before connecting EEG.
5. Integrate SafetyGate and joint limits.
6. Connect recorded-EEG replay.
7. Add causal streaming and latency measurement.
8. Add live acquisition only after replay tests pass.

Do not begin with live EEG or hardware actuation. The first integrated milestone is reproducible recorded-EEG replay controlling virtual hands only.
