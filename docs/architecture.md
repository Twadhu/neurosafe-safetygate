# NeuroSafe system architecture

NeuroSafe has one primary research track and two supplementary integration directions. The
primary track is an event-driven motor-control core for an embodied wheeled robot. The EEG
replay path connects recorded neural-model outputs to the 3D Gazebo robot through an independent
SafetyGate. The upper-limb and voice/text interfaces remain a separate research branch.

## 1. Primary track: embodied neuromorphic motor core

```mermaid
flowchart TD
    A[Virtual robot sensors] --> B[Timestamped observation]
    B --> C[Route planner and candidate motions]
    C --> D[Event-driven spiking action selector]
    D --> E[Proposed motor action]
    E --> F[Independent SafetyGate]
    F -->|EXECUTE| G[Simulated robot]
    F -->|RESTRICT| G
    F -->|SAFE_STOP| H[Zero motion]
    G --> I[Measured motion feedback]
    I --> J[Adaptive body model]
    J --> D
    B --> F
```

The action selector chooses among candidate motor skills. The body model adapts its translation
and turning gains from the motion that was actually applied and independent pose feedback. In
adaptive-spiking mode, a separate reward-modulated eligibility-trace learner adjusts bounded
motor-skill weights from measured waypoint progress and heading alignment. It learns only after
fresh odometry and an executed or restricted action; safety stops discard pending traces. The
SafetyGate remains outside the adaptive controller: it rejects invalid or stale observations,
checks emergency-stop state and swept obstacle clearance, and can restrict speed. Its decision
is logged independently of the selector.

The current spiking selector is a software model running on a conventional processor. The word
*neuromorphic* refers to its event-driven spiking computation model, not to a neuromorphic chip
or dedicated hardware. See [embodied control](embodied_control.md) for the control loop,
simulator assumptions and benchmark.

## 2. Recorded EEG to the 3D Gazebo robot

```mermaid
flowchart TD
    A[PhysioNet EDF recordings] --> B[MNE preprocessing and cue windows]
    B --> C[Participant-disjoint three-class EEG model]
    C --> D[REST / LEFT / RIGHT probabilities]
    D --> E[ROS 2 EEG replay node]
    E --> F[EEG SafetyGate]
    L[Gazebo simulated lidar] --> F
    F -->|accepted intent and speed scale| G[Event-driven spiking motor selector]
    G --> H[Adaptive body model and motion-level SafetyGate]
    H --> J[Position-dependent actuator-gain zone]
    J --> I[3D Gazebo mobile robot]
    I --> L
    I --> O[Gazebo odometry]
    O --> H
```

The Safety Intelligence Lab exports the same raw probability columns consumed by the ROS 2
replay node. The replay node selects a held-out participant and publishes one recorded trial
at a time. An input SafetyGate checks confidence and uncertainty against the current simulated
obstacle context. Accepted LEFT / RIGHT intent biases the event-driven spiking action selector
toward an available safe arc or pivot. The adaptive body model then uses Gazebo odometry to
update its motion gains, and a second motion-level SafetyGate checks sensor freshness and swept
clearance before velocity is published. An explicit STOP is sent when replay ends.

This is an offline software-in-the-loop connection between recorded EEG, the neuromorphic
motor-control model and the 3D Gazebo robot. It is not live EEG control or physical-robot
validation. See [the EEG-to-Gazebo guide](ros2_gazebo.md).

The Gazebo world also includes a visible amber region that injects separate forward and turn
actuator-gain reductions. The robot's position selects a dedicated body-model context, and
odometry feedback lets the model learn and compensate for the changed actuation. This is a
controlled software disturbance, not a physical floor-friction model.

Patch 2 adds a rear lidar, a reverse manoeuvre for `BACK`, a multichannel input topic and a terrain
model with an online surface estimator. All surface effects are injected by the motor node and the
estimator is one-sided (it can only slow the chair or add margin). See [terrain](terrain.md).

## 3. Supplementary upper-limb research

The [upper-limb research branch](https://github.com/Twadhu/neurosafe-safetygate/tree/research/upper-limb-interfaces)
contains virtual-arm kinematics and text, voice and EEG-related input experiments. It is kept
separate from the primary wheeled-robot controller so that arm-specific movement limits,
actuator interfaces and safety policies can be developed without destabilizing the main track.

## Safety and evidence boundaries

- `EXECUTE`, `RESTRICT` and `SAFE_STOP` are software policy outcomes, not a safety certification.
- The spiking selector runs on conventional computing hardware.
- The EEG inputs are prerecorded, visually cued PhysioNet data, not live or continuous intent.
- Gazebo lidar and robot motion are simulated and are not synchronized with the EEG recordings.
- The current work does not validate a physical robot, a clinical benefit, or a medical device.
- Hardware integration requires a dedicated adapter, independent stop interlock, measured
  braking limits, sensor validation and an approved test protocol.
