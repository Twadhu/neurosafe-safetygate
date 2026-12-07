# NeuroSafe development roadmap

## Embodied simulation

- Delivered: virtual delivery with live route obstruction, traction changes, sensor outage,
  and an independent emergency stop.
- Delivered: matched fixed, periodic-adaptive, and spiking-adaptive comparisons plus step logs.
- Delivered: the Safety Intelligence Lab with seeded fault injection, overconfident-error challenges, independent directional sensor vetoes, risk-coverage sweeps, and downloadable evidence.
- Delivered: participant-disjoint recorded PhysioNet EEG probabilities can be replayed through ROS 2 into the 3D Gazebo robot, where SafetyGate uses independent simulated lidar context.
- Next validation: add layouts and sensor-noise regimes beyond the seeded demonstration,
  and measure how selector activity relates to total CPU time and control latency.

## First physical wheeled robot

- Identify the university platform and its supported velocity interface.
- Measure independent position/heading feedback and obstacle sensor freshness.
- Verify watchdog, manual stop, braking and steering limits at bench speed.
- Run the same delivery curriculum and compare repeatability against the simulation.

## Supplementary inputs and platforms

The existing offline EEG command evaluation remains a separate research protocol. Use its
uncertain command examples to evaluate input adapters before connecting a live interface.
The [upper-limb research branch](https://github.com/Twadhu/neurosafe-safetygate/tree/research/upper-limb-interfaces)
contains the existing virtual-arm kinematics, voice/text input, and EEG replay. Physical
manipulation would require a dedicated actuator adapter and robot-specific movement limits.
