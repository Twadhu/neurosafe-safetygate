# Original EEG command architecture

For the current mobile-robot controller and simulated delivery loop, see [embodied control](embodied_control.md).

```mermaid
flowchart LR
    A[EEG or synthetic command source] --> B[Prediction and probabilities]
    B --> C[Confidence and entropy]
    S[Obstacle, timeout, emergency stop, blocked direction] --> D[NeuroSafe SafetyGate]
    C --> D
    D -->|EXECUTE| R[Robot command]
    D -->|RESTRICT| R
    D -->|SAFE_STOP| X[Stop]
    D --> L[Experiment log and dashboard]
```

The prediction model never controls the robot directly. The SafetyGate receives both the
model output and robot safety context. Hard safety constraints override confidence. An optional\nindependent blocked-directions list lets local sensors veto a requested direction even when the\nmodel is highly confident. The Safety Intelligence Lab stress-tests this context alongside\nconfidence, stale messages, communication loss, and emergency stops. Version 0.2
also keeps scenario generation separate from evaluation, allowing every threshold to be tested on
exactly the same predictions and obstacle conditions.

## Decision policy

| Decision | Condition | Robot behaviour |
|---|---|---|
| EXECUTE | Confidence at or above execute threshold and all safety checks pass | Normal command |
| RESTRICT | Moderate confidence and all safety checks pass | Reduced-speed command |
| SAFE_STOP | Low confidence, high uncertainty, obstacle, blocked requested direction, timeout, invalid data, or emergency stop | Stop |

## Reproducible stress testing\n\nSee [Safety Intelligence Lab](safety_intelligence_lab.md) for seeded fault injection, threshold\nsweeps, risk-coverage analysis, trial-level exports, and the documented limitation that a\nconfidence-only model cannot detect every confidently wrong command.\n\n## Current boundaries

- The synthetic experiment validates software logic, not clinical safety.
- The first EEG model is subject-specific and uses public offline data.
- Cross-subject generalization, calibrated uncertainty, ROS2, Gazebo, and hardware are later milestones.
- The lightweight differential-drive simulator validates command integration, not full robot dynamics.

