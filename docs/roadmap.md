# NeuroSafe development roadmap

## Embodied motor-control core

- Delivered: virtual delivery with route obstruction, traction changes, sensor outage and an
  independent emergency stop.
- Delivered: fixed, periodic-adaptive and event-driven spiking-adaptive comparisons with step logs.
- Delivered: the Safety Intelligence Lab with seeded fault injection, overconfident-error
  challenges, directional sensor vetoes, risk-coverage sweeps and downloadable evidence.
- Delivered: participant-disjoint recorded PhysioNet EEG probabilities replay through ROS 2
  into the 3D Gazebo robot, where SafetyGate filters intent, the spiking selector biases safe
  motor candidates, and the adaptive body model learns from simulated odometry feedback.
- Delivered (phase 2, simulator): marker-free contextual motor memory, forward-model prediction
  error, stall detection and a hidden-context shift benchmark; see the 2026-12-08 report.
- Delivered (phase 2b, simulator): actuator inertia and braking dynamics with a hidden-hazard
  stress test; see the 2026-12-08 phase 2b and 2c reports (margin-keeping stops, braking
  calibration). Delivered (phase 2d, simulator): an opt-in, tested recovery manoeuvre inside the
  safety margin (gate path off by default). Open: surface-dependent braking, sensor latency,
  corridors and multiple obstacles for the recovery, and a platform that cannot reverse.
  Delivered (phase 3, simulator and ROS wiring): context-memory checkpoint, the ROS node can run the
  contextual controller, and a recorded-EEG steering x context study. Finding: decoder quality and
  interface throughput dominate; the memory does not change completion time. Open: a real Gazebo run
  of the contextual node, longer steering windows, per-participant bias calibration.
- Next validation: add layouts and sensor-noise regimes beyond the seeded demonstration, and
  measure selector activity against total CPU time and control latency.

## First physical wheeled robot

- Identify the university platform and its supported velocity interface.
- Measure independent position/heading feedback and obstacle sensor freshness.
- Verify watchdog, manual stop, braking and steering limits at bench speed.
- Run the same delivery curriculum and compare repeatability against the simulation.

## Supplementary upper-limb and input research

The [upper-limb research branch](https://github.com/Twadhu/neurosafe-safetygate/tree/research/upper-limb-interfaces)
contains virtual-arm kinematics and text, voice and EEG-related input experiments. It remains
separate from the main wheeled-robot controller. Physical manipulation requires a dedicated
actuator adapter, joint-specific movement limits, independent sensing and arm-specific safety
policies.

## Live EEG and hardware research

- Design a continuous EEG acquisition and inference protocol with appropriate ethics approval.
- Synchronize live EEG timestamps with robot state, lidar and actuator telemetry.
- Evaluate continuous REST detection and direction decoding on unseen participants.
- Keep a manual emergency stop and watchdog independent of the EEG model.
- Validate any hardware adapter and braking envelope before low-speed physical trials.
