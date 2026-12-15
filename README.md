# NeuroSafe SafetyGate: Event-Driven Motor Brain for Embodied Robots

NeuroSafe is a simulation-first research platform for an embodied assistive mobile robot. Its
main track combines an event-driven spiking motor-action selector, a body model that adapts from
executed motion feedback, and an independent SafetyGate that can execute, restrict, or stop a
proposed movement. The controller is tested against changing traction, blocked routes, stale
sensor updates, and emergency-stop events.

The term *neuromorphic* describes the software's event-driven spiking control model. The current
prototype runs on a conventional processor; it does not require or claim neuromorphic hardware.

## Run the embodied simulator

From the repository root, using Python 3.10 or later:

```bash
python -m pip install -e ".[dashboard]"
python -m streamlit run app/embodied_simulator.py
```

In the simulator, select **Combined challenge**, reset the mission and choose **Run mission**.
You can also step one update at a time. Try blocking the direct route, changing traction, or
disconnecting the pose and range sensors. The map shows the route and travelled path. The
decision panel shows the gate's response, candidate scores, observed and predicted motion,
and a downloadable step log.

## Safety Intelligence Lab

The Streamlit app also includes a second page, **Safety Intelligence Lab**. Open it from the
app's page navigation to test the command-safety layer independently of the delivery controller.

- Select a challenge profile or tune prediction accuracy, overconfident errors, obstacle events,
  directional sensor conflicts, communication loss, stale commands, and emergency stops.
- Replay one seeded set of synthetic trials against the real NeuroSafe SafetyGate implementation.
- Compare direct execution with gated execution, inspect the risk-coverage curve, and review
  failure categories and individual decisions.
- Export trial-level CSV, threshold-sweep CSV, and a machine-readable JSON report.
- Open **Recorded EEG replay** to download real PhysioNet EDF recordings, run participant-disjoint
  motor-imagery decoding, and replay the resulting REST / LEFT / RIGHT probabilities through the
  same SafetyGate.
- Train a hierarchical EEG decoder that first detects REST versus movement, then selects LEFT
  versus RIGHT. Model selection and threshold calibration use separate participants, with a
  single-stage reference evaluated on the same held-out people.
- Personalize the feature baseline using a short REST calibration block, track slow baseline
  drift only during externally confirmed, quality-checked REST periods, and reject grossly
  corrupted EEG windows before model fitting or movement decisions.

The lab adds an independent directional veto: if local robot sensors mark a direction as blocked,
SafetyGate rejects a command in that direction even when the prediction confidence is high.
It does not infer that a confidently wrong command is wrong when the independent context gives no
contradictory evidence. The lab deliberately reports these residual failures.

**Research boundary:** the fault-injection tab uses synthetic predictions and sensor faults.
The Recorded EEG replay tab separately uses prerecorded, cue-aligned PhysioNet EEG signals. It is
offline replay, not live or continuous intent decoding, and does not include synchronized robot
obstacle telemetry or establish physical-robot safety.

To enable the recorded EEG tab, install its optional dependencies:

```bash
python -m pip install -e ".[dashboard,eeg]"
python -m streamlit run app/embodied_simulator.py
```
The first run downloads the selected participants' EDF files from PhysioNet into `.cache/mne/`;
subsequent runs reuse the local cache.

## Replay recorded EEG in the 3D robot scene

The Recorded EEG replay tab can export three-class REST / LEFT / RIGHT probabilities from
prerecorded PhysioNet EDF data. The same CSV and its matching SafetyGate configuration can be replayed through ROS 2 into
the repository's 3D Gazebo robot. An input SafetyGate checks the recorded probabilities,
then accepted LEFT / RIGHT intent biases the event-driven spiking motor selector. An adaptive
body model uses Gazebo odometry, while a motion-level SafetyGate checks simulated lidar and
swept clearance before a velocity command is sent to the robot.

This is an offline software-in-the-loop demonstration, not live EEG control. The EEG recordings
do not contain synchronized robot sensor data. See the
[3D EEG-to-Gazebo replay guide](docs/ros2_gazebo.md) for setup and launch instructions.

## NeuroSafe Live Demonstration

After building and launching the ROS 2 / Gazebo replay, open the Streamlit multi-page app from
the same sourced ROS 2 environment:

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
source ros2_ws/install/setup.bash
python -m pip install -e ".[dashboard]"
python -m streamlit run app/embodied_simulator.py
```

Select **NeuroSafe Live Demonstration** in the page navigation. It visualises the recorded
EEG probabilities as rate-coded software input events that modulate the gate-approved motor
candidate drive, the actual six skill-neuron states of the SpikeSelector, the fired/selected
motor cell, both independent SafetyGate decisions,
and the robot's odometry-synchronised 3D motion with live LiDAR obstacle returns. Its learning
tab compares body-model gains before, inside and after the low-gain disturbance zone, alongside
predicted-versus-measured motion. The 3D digital twin is reconstructed from Gazebo world
geometry and ROS telemetry; it is not a camera feed. The page needs ROS 2 Python packages and
must run in the same ROS domain as the simulator. Neural units are software motor-skill
channels, not biological neurons or neuromorphic hardware. See the
[Live Demonstration setup guide](docs/ros2_gazebo.md#4-open-the-neurosafe-live-demonstration).

## Reproduce the comparison

```bash
neurosafe embodied
neurosafe embodied --scene combined --seed 42 --seed 101 --output artifacts/embodied.json
```

The three controllers share the same planner, simulated sensors and safety policy. Select
**Fixed**, **Adaptive · periodic**, or **Adaptive · spiking** to compare how they choose actions
and respond to changes in wheel response.

The [personalization and drift adaptation guide](docs/eeg_adaptation.md) explains participant-specific
REST calibration, bounded centre/scale drift adaptation, external confirmation and its strict
no-feedback update policy. The new
[hierarchical EEG training protocol](docs/eeg_hierarchical_benchmark.md) provides
multi-band temporal motor-cortex features, participant-separated model selection, independent
worst-participant false-motion and wrong-direction calibration, and research-only model artifacts. It can run on
PhysioNet EEGMMIDB and MILimbEEG as separate experiments. No cross-dataset pooling is performed.

The [saved benchmark](reports/embodied_benchmark_v1.2.json) records 150 simulated missions
across five scenarios and ten seeds. Under the combined challenge, median mission times were
20.65 s, 15.80 s and 18.05 s respectively. The spiking selector issued fewer selector updates
than the periodic adaptive controller in this sample, while the periodic adaptive controller
completed the combined run sooner. See the [design and evaluation guide](docs/embodied_control.md)
for the protocol, comparison table, and limits. Controller update counts are software telemetry;
physical performance, CPU cost and energy use require separate measurements.

## Related work in this repository

| Area | Entry point |
| --- | --- |
| Embodied mobile robot | [Simulator](app/embodied_simulator.py) and [design guide](docs/embodied_control.md) |
| Confidence-aware command filtering | [SafetyGate](src/neurosafe/safety_gate.py), [Safety Intelligence Lab](app/pages/02_Safety_Intelligence_Lab.py), and the [evaluation protocol](docs/safety_intelligence_lab.md) |
| Recorded EEG replay | [EEG feature and decoding pipeline](src/neurosafe/eeg_commands.py), [hierarchical training](src/neurosafe/eeg_hierarchical.py), [REST adaptation](src/neurosafe/eeg_adaptation.py), [selective decision policy](src/neurosafe/eeg_decision.py), [SafetyGate replay adapter](src/neurosafe/eeg_replay.py), and the [offline EEG protocol](docs/eeg_command_benchmark.md) |
| 3D embodied robot | [ROS 2 and Gazebo world](ros2_ws/src/neurosafe_ros/worlds/neurosafe_world.sdf), [replay node](ros2_ws/src/neurosafe_ros/neurosafe_ros/eeg_replay_node.py), and the [3D replay guide](docs/ros2_gazebo.md) |
| Supplementary upper-limb interfaces | [Upper-limb research branch](https://github.com/Twadhu/neurosafe-safetygate/tree/research/upper-limb-interfaces) |

The upper-limb branch preserves virtual-arm kinematics, text and voice command interfaces, and
offline EEG motor-imagery research. It remains a supplementary research direction, separate
from the main embodied mobile-robot controller. The recorded EEG lab now exports the same
three-class probabilities used by the ROS 2 replay node. The 3D scene exercises the spiking
motor selector and adaptive body model with independent Gazebo lidar and odometry; these
simulated signals are not synchronized with the PhysioNet recordings.

## Verify

```bash
python -m pip install -e ".[dev,eeg]"
ruff check .
python -m pytest --cov=neurosafe --cov-fail-under=85
```

Run the expanded participant-disjoint EEG study (eight participants minimum, twenty recommended):

```bash
neurosafe benchmark-eeg-hierarchical --task steering --subjects 1-20 --rest-baseline-trials 0
neurosafe benchmark-eeg-hierarchical --task steering --subjects 1-20 --rest-baseline-trials 5
neurosafe benchmark-milimbeeg-hierarchical --subjects 1-20 --rest-baseline-trials 5
```

See the [roadmap](docs/roadmap.md) for hardware integration milestones and [MIT license](LICENSE).


## Reward-modulated motor-skill learning

The adaptive-spiking controller now uses bounded reward-modulated eligibility traces to adapt
motor-skill preferences from measured waypoint progress and heading alignment. The live cockpit
shows per-skill weights, eligibility traces, the latest motor reward and weight trajectories.
Safety stops discard pending learning traces, and the independent SafetyGate remains authoritative.
See the [neuromorphic plasticity protocol](docs/neuromorphic_plasticity.md) for the learning rule,
parameters, evaluation plan and scientific boundaries.


### Compare embodied plasticity with a controlled ablation

Run the same seeded adaptive-spiking mission with reward-modulated learning disabled and enabled:

```bash
neurosafe embodied-ablation --scene delivery --seed 42 \
  --output artifacts/embodied_plasticity_ablation.json
```

The paired report includes completion time, goal error, collisions, safety stops, plasticity
updates and final motor-skill weights. It is a simulator-only ablation, not a real-EEG or
physical-robot performance claim.


### Expanded evaluation and safety invariants

CI now compares 100 simulated missions (50 matched pairs) across all five scenes and ten
fixed seeds. The paired report separates completion, safety outcomes and completion-time
differences for jointly completed pairs. Learned weights cannot override an accepted EEG
direction; confirmed HOLD cancels pending credit before learning.

The [30-participant PhysioNet study workflow](.github/workflows/eeg-generalization-study.yml)
screens 30 requested participants for sufficient quality-approved REST and movement trials,
records every exclusion, and compares calibrated versus uncalibrated decoders on identical
scored trials of the eligible cohort with disjoint participant roles. Five REST trials per
eligible participant are reserved from both arms. Both decoder policies HOLD on rejected windows,
and exported research models fit only quality-approved trials. Results must be inspected
from the completed Actions run; the workflow itself is not evidence of accuracy or live
headset integration.


### Cross-mission motor memory

Run the independent simulator training and evaluation:

```bash
python -m neurosafe.embodied.memory
```

The training checkpoint carries only bounded body-model gains and skill weights across 20
training missions, accepting updates only after goal completion without collisions or
clearance-margin violations. Evaluation uses five different seeds and four conditions:
cold start, body memory only, skill memory only, and combined memory. Each of the 100
evaluation missions starts from a fresh controller and may adapt online; its results never
modify the saved training checkpoint. This measures warm-start transfer in the same simulator,
not generalization to unseen human participants or physical hardware. The JSON report is
uploaded by CI. Motor memory is an experimental simulator feature, not yet a live ROS policy.


A second validation gate uses the initial exploratory seeds as validation, not final test
evidence. It selects a single global memory policy only when all validation missions complete
without collisions or margin violations, mean completion time improves, and no scenario is
more than 5% slower than cold start. Otherwise it retains cold start. A separate five-seed
final test compares the locked choice with cold start across all five scenes (50 missions).
The 5% tolerance is an experimental design choice, not a safety certification.


## Phase 2: predictive embodied motor intelligence

The experimental `PredictiveMotorController` infers hidden body contexts from measured
motion and prediction error, recalls bounded context priors, and detects persistent stalls.
The hidden-context benchmark varies surface gains, boundaries, obstacles and actuation noise.
Predictive clearance is opt-in; the phase-1 controller remains the default.

```bash
python -m neurosafe.embodied.shift
```

See the [phase-2 research report](reports/phase2_predictive_motor_intelligence_2026-12-08.md)
for the supplied local evaluation, including slower completion times, improved prediction
fidelity, reduced overspeed exposure, and stall detection. CI reproduces the benchmark and
uploads the JSON artifacts. The experimental controller is not yet integrated into live ROS.

The [completed phase-1 and EEG follow-up](reports/motor_learning_evidence_2026-12-07.md)
records the final skill-memory test and the actual PhysioNet cohort results. The latter
included 24 eligible participants out of 30 screened, and hierarchical movement coverage
remained below 1%; it is not evidence of a usable generalized EEG control interface.


## Phase 2b: actuator inertia and braking-aware safety

The phase-2b simulator study adds acceleration, braking and turn-rate limits, a hidden popup
hazard, braking-path clearance checks and a stopping-distance speed governor. The legacy
instant-response behaviour remains the default; inertia-aware control is opt-in.

Run the stress study with:

```bash
python -m neurosafe.embodied.shift
```

See [the phase-2b report](reports/phase2b_inertia_stress_2026-12-08.md) for the four
actuator profiles and paired results. The study found that inertia-blind control can collide
or falsely halt, while an inertia-aware controller avoided collisions in the reported seeds
at the cost of slower progress and occasional safe blocking. A controller that overestimates
braking performance also collided. The sight-distance cap is informed by the synthetic
hazard generator, and stopping inside the safety margin still lacks a recovery manoeuvre.

This remains simulation-only evidence. It does not validate physical robots, EEG decoding,
sensor latency, payload changes, slopes or wheel-slip dynamics.


## Phase 2c: braking calibration and margin-keeping stops

Phase 2c adds a speed cap that reserves distance for the configured safety margin, a one-sided
braking estimator based only on sufficiently long hard-braking episodes, and a free-space
start-up braking calibration. It compares naive, phase-2b-aware, margin-aware, mismatched and
mismatched-calibrated actuator beliefs on held-out simulator seeds. The report documents the
trade-off: margin-aware runs removed collisions and margin entries in the reported cells but
took longer; calibration reduced much of the wrong-belief damage but did not eliminate every
margin entry. It cannot model surface-dependent braking, changing payloads, sensor latency,
wheel slip, or physical hardware.

See [the phase-2c braking report](reports/phase2c_braking_margin_2026-12-08.md).

## Phase 2d: recovery manoeuvre inside the safety margin

A body with inertia can stop inside the safety margin after a late hazard, where the gate vetoes
every motion. Phase 2d adds an opt-in `SafetyGateConfig(recovery_enabled=True)` path (off by
default) that accepts only a slow move that never gets closer to the obstacle and ends farther, and
a controller option `recovery=True` that brakes, retreats and hands control back. Emergency stop,
communication loss, stale commands, blocked directions and confidence checks still apply. On fresh
simulator seeds every mission that would otherwise have idled inside the margin finished, with no
collisions. Simulator only; one circular obstacle in an open arena.

See [the phase-2d recovery report](reports/phase2d_recovery_margin_2026-12-08.md).

## Gazebo wiring, reverse and terrain (patch 2)

The 3D chair now has a rear lidar, can reverse on a `BACK` intent when the space behind is clear, can take
EEG, voice and silent-speech readings through one ROS topic, and can drive over a course with asphalt,
mud, slippery ground, water, a bump and a pothole. The chair is not told the surface: it estimates it
from how it actually moves and only ever slows down or adds margin. In the study (`python -m
neurosafe.terrain_study`) it stops inside the free distance on slippery ground where the blind chair does
not, at the price of a crossing about 50% slower. Surface effects are injected by the motor node (not by
Gazebo friction), the pothole has no depth, and voice and throat are simulated. Simulation only.

See [terrain guide](docs/terrain.md) and [the Gazebo guide](docs/ros2_gazebo.md).

## Phase 3: recorded EEG steering with contextual memory

The contextual controller's memory can now be saved and loaded (`embodied/checkpoint.py`; a bad file
means a cold start), the ROS motor node can run it (`controller_kind:=contextual`,
`context_checkpoint_path`, `enable_recovery`; defaults unchanged), and a closed-loop study replays the
recorded PhysioNet decoder decisions as left/right steering over the autonomous controller. With the
measured decoder almost no mission finishes in 240 s and the memory changes nothing about completion;
a perfect decoder finishes everything but needs 8x the autonomous time because the interface passes one
0.5 s decision per 2 s. Simulator replay only, not live EEG; the ROS changes were not run in Gazebo.

See [the phase-3 report](reports/phase3_eeg_context_memory_2026-12-08.md).
