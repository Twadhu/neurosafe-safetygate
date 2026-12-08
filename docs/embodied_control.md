# Embodied mobile-robot control

NeuroSafe runs a delivery between two indoor stations with a differential-drive robot in
a two-dimensional simulation. The controller receives noisy, timestamped absolute pose
estimates, local obstacle observations and a simulated floor marker. The world model alone
holds true pose and traction. Truth is used for simulation dynamics, collision detection,
visualisation and scoring.

## Control loop

1. A small visibility graph proposes a direct route or a route via either side of a detected
   barrier. A waypoint supplies the local target.
2. The motion layer proposes continuous yaw/forward-rate pairs for advance, left and right arcs,
   both pivot directions, and wait. Current heading, goal error and swept clearance score them.
3. The periodic controller selects the highest current score. The spiking controller quantises
   action evidence, integrates state on bin-change events or a bounded heartbeat, fires above
   a threshold, resets the firing potential and inhibits competing action units.
4. The body model estimates translation and turn gains from the last **executed** movement and
   independent pose feedback. A bounded normalised residual update adjusts compensation.
   The floor marker identifies a context, so the controller can reuse a stored body estimate
   when returning to a known region. The marker does not reveal the true simulated gains.
5. The SafetyGate rejects stale/invalid observations and an active emergency stop. It checks a
   short swept trajectory for obstruction and relaxes speed near the margin. This check runs
   every tick, including ticks where the spiking selector keeps its previous choice. It remains
   independent of the learned gains and retains EXECUTE, RESTRICT and SAFE_STOP in the log.

The fixed controller uses unit body gains without adaptation. Both adaptive controllers use the
same gain estimator, scores, simulated sensing, route planner and checks. This implementation
uses a conventional processor; the term *neuromorphic* refers to the event-driven spiking
selection model. Candidate scores and safety checks still run every period. A reduction in
selector updates does not measure full computation, power, or inference latency.

## External intent input

The motor controller also accepts an optional high-level intent (`LEFT`, `RIGHT`, `FORWARD`
or `STOP`). A directional intent raises the score of the matching candidate only when that
candidate already passes the swept-clearance filter. It therefore biases the spiking selector
without inserting an unsafe action into the candidate set. A STOP intent clears pending spikes
and returns a zero-motion action. An external SafetyGate may also supply a reduced speed scale;
the controller applies that scale before remembering the executed motion, so body-model feedback
uses the motion that was actually sent.

The ROS 2 EEG-to-Gazebo node uses this interface: accepted recorded LEFT / RIGHT probabilities
bias the spiking selector, REST holds the robot, and odometry feedback updates the adaptive body
model. This is offline replay, not continuous or live brain control. The node can also run the
contextual controller (`controller_kind:=contextual`) and persist its context memory to
`context_checkpoint_path`; a corrupt or mismatched file starts cold. This path was not run under Gazebo.

## Safety policy stress testing

The separate [Safety Intelligence Lab](safety_intelligence_lab.md) evaluates the same
SafetyGate policy with controlled command-prediction and sensor faults. It adds an optional
directional sensor context: local sensing can mark LEFT, RIGHT, or FORWARD as blocked, and the
gate rejects a command that conflicts with that context even when its model confidence is high.
This directional veto is exercised in the stress lab; the current delivery world still uses its
existing swept-clearance check and does not claim a complete physical sensor map.

The stress lab also includes deliberately overconfident wrong predictions. These expose a
fundamental limitation: confidence alone cannot prove that an intent prediction is correct.
The dashboard reports confidently wrong commands that remain accepted when no independent
sensor evidence contradicts them. All injected prediction and fault rates are synthetic controls.

## Interactive demonstration

- Start **Combined challenge** and inspect the planned route.
- Use the sidebar to add the central barrier, emulate low traction in the marked region, drop
  sensor updates or engage the independent stop input.
- Inspect the currently selected skill, gate reason, and the predicted and measured forward
  and turn estimates. Download the CSV to reproduce the decision sequence.
- Compare the three controllers under one shared seed using the paired comparison below the map.

The simulated plant applies rate commands immediately and uses idealised obstacle detections;
its geometry, stopping model, margins, fault recovery behaviour and pose estimates are
simulation assumptions. For a small university robot, implement sensor and motor adapters
for timestamped localisation, obstacle observations and velocity commands. Measure braking
and sensing limits and validate the stop interlock before running a physical delivery.
The current benchmark does not validate any physical robot or certify a safety system.

## Seeded comparison

The [committed data](../reports/embodied_benchmark_v1.2.json) contain 5 scenarios × 10 seeds ×
3 controllers. The simulation starts at the pickup already carrying the parcel. Completion is
arrival within 0.15 m of the drop-off position within 42 simulated seconds. The soft/safety
margin checks use the same geometry across all modes. Sampled truth clearances are reported
from the post-step footprint. A selector update is one periodic selection or one event/heartbeat
integration, depending on the mode.

| Scenario | Median seconds, fixed | Median seconds, periodic adaptive | Median seconds, spiking adaptive | Median selector updates, periodic / spiking |
| --- | ---: | ---: | ---: | ---: |
| Standard delivery | 10.80 | 10.80 | 10.80 | 108 / 36 |
| Low traction | 13.70 | 11.15 | 11.15 | 111.5 / 38 |
| Blocked corridor | 16.00 | 15.90 | 16.25 | 159 / 81 |
| Sensor outage | 11.50 | 11.50 | 11.50 | 108 / 37 |
| Combined | 20.65 | 15.80 | 18.05 | 151 / 88 |

All 150 runs completed, with zero simulated contacts and zero sampled clearance violations.
This is evidence for these scenarios only. Adaptation improves the low-traction cases in this
benchmark. The spiking selector uses fewer selection updates and can trade arrival time for
that reduction. The results do not establish an overall advantage over periodic adaptive
control or transfer from prerecorded EEG to autonomous delivery.

To regenerate from a terminal with Bash:

```bash
neurosafe embodied --seed 101 --seed 102 --seed 103 --seed 104 --seed 105 \
  --seed 106 --seed 107 --seed 108 --seed 109 --seed 110 \
  --output reports/embodied_benchmark_v1.2.json
```
