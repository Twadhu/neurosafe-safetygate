# Recorded EEG to the 3D Gazebo robot

NeuroSafe can replay the three-class probabilities produced by the **Recorded EEG replay**
experiment in the Safety Intelligence Lab into the repository's 3D Gazebo world. The full
software path is:

`PhysioNet EDF → MNE preprocessing → participant-disjoint EEG model → REST / LEFT / RIGHT
probabilities → ROS 2 replay node → EEG SafetyGate → spiking motor selector + adaptive body
model → motion SafetyGate + Gazebo lidar / odometry → /cmd_vel → 3D robot`.

The replay uses authentic, prerecorded EEG model outputs. Gazebo supplies a separate,
simulated lidar stream. This is an offline software-in-the-loop demonstration, not live EEG
control and not a physical-robot validation.

## 1. Generate the three-class EEG replay files

From the repository root, install the dashboard and EEG dependencies:

```bash
python -m pip install -e ".[dashboard,eeg]"
python -m streamlit run app/embodied_simulator.py
```

Open **Safety Intelligence Lab → Recorded EEG replay**, choose at least four participants,
and select **Download and replay real EEG recordings**. The first run downloads the selected
PhysioNet EDF files into `.cache/mne/`; later runs reuse the cache.

Download these two files from the results section:

- `neurosafe_recorded_eeg_replay.csv`: held-out trials with raw REST, LEFT and RIGHT model
  probabilities, participant IDs, cue labels, run IDs and sample positions.
- `neurosafe_recorded_eeg_safety_config.json`: the exact confidence and uncertainty thresholds
  selected in the dashboard for this replay.

The ROS 2 replay node reads the raw probability columns. It does not trust or reuse the
CSV's previous `safety_output` field. The EEG SafetyGate evaluates each prediction, then the
neuromorphic motor node biases the spiking selector with accepted intent. A second motion-level
check uses fresh Gazebo lidar and odometry before publishing velocity.

## 2. Build the ROS 2 workspace

Supported stack:

- Ubuntu 24.04
- ROS 2 Jazzy
- Gazebo Harmonic
- `ros_gz_sim` and `ros_gz_bridge`

Make the main NeuroSafe Python package available in the same environment, then build the ROS
workspace:

```bash
python -m pip install -e ".[eeg]"
source /opt/ros/jazzy/setup.bash
cd ros2_ws
colcon build --symlink-install
source install/setup.bash
```

## 3. Launch the 3D replay

Pass absolute paths to the two downloaded files. The parameter name
`held_out_subject` is retained for compatibility; with the three-class lab CSV it selects
the matching `participant` value.

```bash
ros2 launch neurosafe_ros neurosafe_gazebo.launch.py \
  predictions_csv:=/absolute/path/neurosafe_recorded_eeg_replay.csv \
  held_out_subject:=1 \
  config_path:=/absolute/path/neurosafe_recorded_eeg_safety_config.json \
  loop_replay:=false \
  low_gain_start_x:=1.2 \
  low_gain_end_x:=3.55 \
  low_gain_forward_scale:=0.63 \
  low_gain_turn_scale:=0.68
```

The launch starts Gazebo, bridges lidar, odometry and velocity topics, starts the neuromorphic
motor node, and then starts EEG replay after the world has initialized. Each row is published
at 0.4-second intervals. This is a demonstration playback rate, not the original EEG sampling
rate or the participant's real-time response latency.

- REST is mapped to STOP and produces zero velocity.
- LEFT and RIGHT bias the event-driven spiking selector toward available safe left/right arc
  or pivot candidates. They do not bypass route planning or obstacle checks.
- The adaptive body model updates its forward and turn gains from Gazebo odometry and the
  movement actually applied.
- The EEG SafetyGate can restrict or stop a prediction because of low confidence, high
  uncertainty, a nearby obstacle, stale data or an emergency-stop signal. A second motion-level
  check validates fresh odometry and swept obstacle clearance before publishing velocity.
- At the end of the CSV, the replay node publishes an explicit STOP and ends by default.
  Set `loop_replay:=true` only when a repeating demonstration is wanted.

## Guided replay (route-aware operator)

By default the replay plays the CSV in file order, so the LEFT / RIGHT cues have nothing to do with
where the planned route needs the robot to go. With `guided_replay:=true` the motor node
publishes `operator_need` (LEFT or RIGHT, toward the next waypoint) in `/neurosafe/status`, and
the replay node draws one recorded trial of that cue every period (REST until the route is known),
the same operator model as the 2D closed-loop study. Use `replay_seed:=N` to repeat a run.
It is still a replay of recorded decisions, not a person driving the robot.

The SafetyGate thresholds decide how much of a three-class decoder reaches the robot. With the
lab defaults (execute 0.80, restrict 0.60) only about 3-9% of the recorded windows reach EXECUTE,
so the robot barely moves; a policy such as execute 0.60, restrict 0.45, maximum entropy 1.0 lets
the replay drive the robot. Lowering the thresholds weakens the gate, so choose and freeze them
before reporting a result.

```bash
ros2 launch neurosafe_ros neurosafe_gazebo.launch.py \
  predictions_csv:=/absolute/path/neurosafe_recorded_eeg_replay.csv \
  held_out_subject:=1 guided_replay:=true replay_seed:=1 \
  config_path:=/absolute/path/neurosafe_recorded_eeg_safety_config.json
```

## World geometry notes

The world was checked in headless Gazebo Harmonic against the odometry and the planner:

- Both wheel joints use `expressed_in="__model__"` for their axis. Without it the axis is read in the
  wheel's own rotated frame, the wheels spin about the vertical and the robot barely moves
  while `/odom` keeps counting.
- The caster center is at `z = -0.075 m`. Its bottom is level with both wheel bottoms at
  `z = -0.12 m`, keeping the lidar level so it does not see the floor as a wall. The caster has zero friction.
- The front obstacle is a thin pole at the same place as the 2D barrier (`x = 2.65 m`). The Gazebo
  footprint is conservatively 0.55 m, so lidar points are inflated by 0.23 m; a wide obstacle
  leaves no corridor at the fixed route markers (`y = +/-0.9 m`) and the planner reports
  "no clear route". Keep any obstacle half-width under about 0.10 m, or change the markers.

## Adaptive body-model disturbance zone

The Gazebo world shows an amber floor patch between x = 1.2 m and x = 3.55 m. While the
robot is inside this region, the ROS 2 node applies a controlled actuator-gain disturbance:
forward command gain is 0.63 and turn command gain is 0.68. It labels the observation
`low_gain`, allowing the adaptive body model to learn a separate set of gains from odometry.
Outside the patch, the node restores unit actuator gains and the `base` body model.

This is a software-injected actuator-gain experiment, not a physical friction material or a
measurement of real floor traction. It provides a repeatable way to demonstrate whether the
body model detects a change in executed motion and compensates for it.

The four launch parameters can be changed to move the region or vary the disturbance strength.
The live status message reports the active body zone and the forward/turn plant scales.

## 4. Open the NeuroSafe Live Demonstration

Keep the ROS 2 environment sourced in the terminal that starts Streamlit. Install the optional
dashboard dependencies if needed, then launch the existing multi-page app:

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
source ros2_ws/install/setup.bash
python -m pip install -e ".[dashboard]"
python -m streamlit run app/embodied_simulator.py
```

Choose **NeuroSafe Live Demonstration** from the Streamlit page navigation. The page subscribes
to the EEG prediction, safety/motor status, LiDAR, odometry and velocity topics. It shows decoded
class probabilities, the independent gate decision, selected spiking motor skill, aggregate
neural counters, body-model adaptation, sensor freshness and a 3D digital-twin reconstruction.

The 3D view is reconstructed from the known Gazebo world geometry plus live odometry and LiDAR
returns. It is not a Gazebo camera stream. The EEG panel displays the classifier's REST / LEFT /
RIGHT probabilities, not raw EEG voltage traces. The learning tab compares the body model's
predicted forward/turn motion with the independent odometry measurement, and highlights the
active low-gain context when the robot enters the amber zone.

The ROS bridge uses the sensor-data QoS profile for LiDAR and odometry, then processes callbacks
on a dedicated background executor thread so the Streamlit refresh loop does not need to spin
ROS callbacks itself. The page separately reports missing or stale control/sensor streams. If
the page reports that ROS 2 is unavailable, run Streamlit inside the sourced ROS 2 Jazzy Python
environment. The dashboard and Gazebo nodes must share the same ROS domain and be able to
discover one another over the network.

### Neural signal path and live safety telemetry

The /neurosafe/status JSON payload includes a neural_activity object:

- input_probabilities contains the recorded EEG classifier's REST/STOP, LEFT and RIGHT
  probabilities.
- input_rate_code converts each class probability into a deterministic 12-slot software
  rate-code pulse train. For accepted LEFT / RIGHT commands, the selected class's quantised
  event count is passed as intent confidence into the motor controller and modulates the
  preferred motor-candidate score before the SpikeSelector update. This is a software rate code,
  not raw EEG samples or recorded biological spikes.
- candidate_scores, encoded_candidate_levels and membrane_potentials expose the current
  six motor-skill channels inside the actual SpikeSelector.
- fired_neurons identifies the skill channels that crossed the software firing threshold at
  the most recent selector update; selected_neuron reports the chosen motor skill.
- gated_intent and eeg_gate_decision show whether the EEG SafetyGate accepted or stopped the
  requested direction. The diagram dims raw LEFT / RIGHT input pathways when the gate does not
  approve that direction.
- gated_intent_rate reports the rate-code intensity passed to the motor controller.
- network_totals reports cumulative event, spike and selector-update counters.

The live scene uses Gazebo odometry to place the robot, /cmd_vel to draw the commanded motion
vector, and LiDAR returns to mark the nearest observed obstacle. The scene highlights a
SafetyGate stop state and reports both the nearest LiDAR return and swept_clearance_m, the
controller's predicted clearance along the proposed motion horizon. The EEG input gate and
the independent motion gate are shown separately. The neural pathway view distinguishes raw
classifier activity from the direction actually approved by the EEG SafetyGate.

The adaptive-learning plot shades the observed periods before entering the low-gain zone,
inside the zone, and after leaving it. The three phase summaries are calculated from the
bounded live status history, so a phase remains labelled as not observed until the robot
actually reaches it. The body model learns from simulated Gazebo odometry and the injected
software actuator-gain disturbance, not from physical traction measurements.

These are software-level motor-skill units and controller telemetry. They are not individual
biological neurons, a neuromorphic hardware trace, or a certified safety measurement.

## 5. Inspect the ROS 2 topics

| Topic | Type | Purpose |
|---|---|---|
| `/neurosafe/eeg_prediction` | `std_msgs/String` | Recorded EEG probabilities and selected command |
| `/scan` | `sensor_msgs/LaserScan` | Simulated Gazebo lidar |
| `/odom` | `nav_msgs/Odometry` | Robot pose and motion feedback for the body model |
| `/neurosafe/emergency_stop` | `std_msgs/Bool` | Independent manual stop input |
| `/neurosafe/status` | `std_msgs/String` | SafetyGate decision, confidence and reasons |
| `/cmd_vel` | `geometry_msgs/Twist` | Velocity command sent to the Gazebo robot |

The replay node supports the current three-class lab export, including REST, and the
neuromorphic motor node passes accepted LEFT / RIGHT intent into the spiking action selector.
It retains compatibility with older two-class CSV files containing `held_out_subject`,
`left_probability` and `right_probability`. The older format cannot express a REST class;
use the three-class lab export for the full EEG-to-robot demonstration.

## 6. Sensor validation and live diagnostics

The ROS 2 motor node validates incoming EEG messages before they reach the controller:
the probability vector must be finite and sum to one, the selected command must match the
highest-probability class, and future-dated messages are rejected. Old messages remain subject
to the SafetyGate command timeout.

Odometry quaternions are validated before conversion to planar pose. LiDAR ingestion checks the
scan metadata and requires at least half of the beams to be valid. Positive-infinity readings
are treated as no-return beams at the sensor's maximum range; NaN, negative-infinity and
out-of-range readings are discarded. An empty or severely corrupted scan causes a fail-closed
stop.

Every valid near-field beam is projected into the world frame using the current robot pose and
the front-lidar offset. The projection no longer samples only a sparse subset of the scan.
The point-cloud inflation is derived from the 0.55 m wheel-to-wheel footprint in the
Gazebo model, so the shared controller's smaller circular body approximation is expanded to
cover the robot's circumscribed footprint before checking swept clearance.

The /neurosafe/status message reports valid/total beam counts, sensor ages, EEG confidence and
entropy, spiking events and spikes, adaptive body-model updates, learned body gains, and the
body model's predicted versus odometry-measured forward/turn motion. These are diagnostic
telemetry values, not certified safety measurements.

Inspect the live diagnostics from another terminal:

```bash
ros2 topic echo /neurosafe/status
ros2 topic hz /scan
ros2 topic echo /cmd_vel
```

Test the independent emergency stop, then release it:

```bash
ros2 topic pub --once /neurosafe/emergency_stop std_msgs/msg/Bool "{data: true}"
ros2 topic pub --once /neurosafe/emergency_stop std_msgs/msg/Bool "{data: false}"
```

## 6b. Assistive wheelchair profile (a secondary application)

NeuroRobotics is the research project. An assistive wheelchair for people who cannot use a hand
or joystick (for example after a severe spinal injury) and steer by motor imagery is one
application of it, so the chair is a *platform profile*, not a new project. The same decoder, the
same SafetyGate confidence thresholds and the same spiking motor controller run on both.

Start it with one launch argument:

```bash
ros2 launch neurosafe_ros neurosafe_gazebo.launch.py \
  predictions_csv:=/path/replay.csv held_out_subject:=2 \
  guided_replay:=true replay_seed:=2 profile:=wheelchair
```

`config/wheelchair.json` is the same profile as a plain SafetyGate config (for the command-line
tools). The profile lives in `src/neurosafe/wheelchair.py`.

| Setting | Unchanged robot | Wheelchair profile |
| --- | --- | --- |
| Planner cruise speed | 0.44 m/s | 0.35 m/s (command cap 0.385 m/s) |
| Planner turn rate | 1.25 rad/s | 0.50 rad/s |
| Acceleration / braking | none (instant) | 0.30 / 0.50 m/s^2, also enforced on `/cmd_vel` |
| Braking distance at cruise | 0 | 0.12 m, planned for, plus 0.10 m kept free after stopping |
| EEG-input gate, hard stop distance | 0.35 m | 0.45 m (lidar range) |
| EEG confidence thresholds | as configured | **unchanged** (a profile can only make the gate stricter) |

Not changed: the decoder, the confidence thresholds, the watchdogs, and the emergency stop, which
still cuts velocity at once. The numbers are conservative design inputs for the simulation, not
datasheet values: replace them with the figures of the real chair before any claim about it.

The controller is told about the chair's inertia. Without that, a controller that assumes an
instant body sees the slow chair "not achieving its command" and latches a safe stop (0 of 48
simulated missions finished in the 2D check below), so the profile is needed, not decorative.

Checked in the 2D closed loop (48 missions: 6 scenario families x 8 fresh seeds, contextual
controller, no EEG): unchanged robot 48/48 reached the goal in 12.8 s on average; the chair
without the profile 0/48; the chair with the profile 48/48 in 19.1 s with 0 collisions and 0
margin violations. The peak body speed was 0.52 m/s in the worst mission, at an ice-patch
transition (the floor gain there is about 1.3 times the model's belief); the nominal cruise is
0.35 m/s.

Checked in Gazebo (headless, guided replay, `profile:=wheelchair`, default gate config): with
perfect recorded decisions the chair reached the goal (4.8, 0) in 3 of 3 runs (seeds 1-3, about
34-35 s of simulated time); the unchanged robot reached it in 1 of 3 and stopped near x = 1.8 m
in the other two (cause not investigated). Commanded speed stayed at or below 0.23 m/s, the turn
command at or below 0.51 rad/s, and the commanded acceleration at 0.30 m/s^2 (the floor
disturbance is applied after the limiter, so it can add a short step). The closest approach to
the pole was 0.71-0.78 m between centres. With the new decoder (participant 2) and the relaxed
gate (execute 0.60, restrict 0.45, entropy 1.0) one run reached the goal after about 119 s of
simulated time. These are small samples of a replay of recorded decisions, not a person
driving, and not a test on patients. The wheelchair look in the Gazebo model (seat, backrest,
armrests) is visual only: it has no collision and sits above the lidar plane, so `/scan` is
unchanged.


## 6c. Optional gate guards

The EEG-input gate can add calibration, k-of-n confirmation and a stream health monitor. All are
off by default, and a guard can only turn a motion into a stop. Details, measurements and the
holes found by randomised tests are in `docs/safety_gate_hardening.md`.

```bash
ros2 launch neurosafe_ros neurosafe_gazebo.launch.py profile:=wheelchair \
  gate_temperature:=1.23 gate_health_monitor:=true gate_health_flip_limit:=99
```

Use `gate_confirm_required` / `gate_confirm_window` only on a live stream of overlapping windows.
For the guided replay (independent recorded rows) raise `gate_health_flip_limit`, or the flapping
check keeps the chair stopped.

## 6d. Integrated EEG / voice / silent-speech simulation

`integrated_simulation.launch.py` replaces the recorded replay with three deterministic simulated
intent publishers and connects them through `FusionRuntime` and `StreamingBrain`:

```bash
ros2 launch neurosafe_ros integrated_simulation.launch.py \
  profile:=wheelchair scenario:=agreement seed:=42
```

The motor node receives `/neurosafe/fused_prediction` with `use_policy_gate:=true`. `PolicyGate`
changes only source-dependent confidence thresholds. Obstacles, stale data, communication loss,
emergency stop and the independent motion-level gate keep their existing authority. This launch
never starts a physical input adapter.

Fusion channel callbacks only buffer evidence. A `batch_window_seconds` timer (default 0.05 s)
advances the brain once with an atomic snapshot of all fresh channels, so a motor control tick
between two simultaneous channel callbacks cannot see a first-channel motion decision. If a
conflicting channel arrives in a later batch after motion was published, fusion emits a fresh
`STOP` with `status=conflict_revocation` and `revokes_decision_id`; it never leaves the earlier
motion command unrevoked.

Each input publishes the common `neurosafe.intent-channel` JSON schema on:

| Topic | Optional real adapter |
| --- | --- |
| `/neurosafe/channels/eeg` | `live_eeg_input` using LSL |
| `/neurosafe/channels/voice` | `voice_input` using local Vosk + sounddevice |
| `/neurosafe/channels/silent_speech` | `silent_speech_input` using serial EMG |

Real acquisition is explicit and separate from the integrated simulation launch. Examples:

```bash
ros2 run neurosafe_ros voice_input --ros-args \
  -p mode:=real -p model_path:=/absolute/path/to/local/vosk/model

ros2 run neurosafe_ros silent_speech_input --ros-args \
  -p mode:=real -p real_hardware_enabled:=true \
  -p serial_port:=/dev/ttyUSB0 -p calibration_path:=/absolute/path/emg_calibration.json

ros2 run neurosafe_ros live_eeg_input --ros-args \
  -p source_mode:=real -p real_eeg_opt_in:=true \
  -p decoder_joblib:=/absolute/path/trusted_fitted_decoder.joblib \
  -p calibration_path:=/absolute/path/eeg_calibration
```

Live EEG cannot emit movement before the REST and movement calibration states complete. External
calibration cues use `/neurosafe/live_eeg/calibration_condition` with `REST`, `LEFT` or `RIGHT`.
Only load trusted model/calibration artifacts. These commands configure adapters; they are not
evidence that a microphone, electrode, headset or decoder was validated.

The `BACK` intent currently produces a safe stop. It must not fall through to autonomous forward
motion; reverse requires a rear-aware controller and rear sensor coverage.

### Reviewed, persistent learning

Pass separate checkpoint directories to retain channel trust and motor learning independently:

```bash
ros2 launch neurosafe_ros integrated_simulation.launch.py \
  channel_learning_checkpoint_path:=/absolute/path/channel-memory \
  learning_checkpoint_path:=/absolute/path/motor-memory
```

Both nodes restore only the latest accepted, checksum-validated snapshot. Missing or invalid files
produce a nominal cold start. There is no unreviewed periodic checkpoint save in this mode.

Every learnable fused brain decision includes a positive `decision_id` (a safety revocation
instead refers to the earlier `revokes_decision_id`). An external reviewer can confirm (+1) or
undo (-1) that decision once by publishing a `std_msgs/String` JSON payload to
`/neurosafe/learning/channel_feedback`:

```json
{"reviewed": true, "decision_id": 1, "reward": 1.0}
```

The runtime rejects an old ID, a duplicate ID, malformed rewards and feedback without a decision.
At least two active channels are required for a comparative trust update. Only bounded channel
gains change; fusion admission limits and both safety gates do not.

After the mission evaluator has reviewed the actual trace, publish this `std_msgs/String` JSON
payload to `/neurosafe/learning/mission_outcome`:

```json
{
  "reviewed": true,
  "completed": true,
  "collisions": 0,
  "margin_violations": 0,
  "safety_violations": 0,
  "samples": 100
}
```

Both checkpoint-enabled nodes validate the same contract and independently save their allow-listed
state. An incomplete mission, any violation, too few samples, or `reviewed != true` cannot rotate
the checkpoints. Publish `std_msgs/Bool` `data: true` to `/neurosafe/learning/rollback` to restore
the previous accepted revision; if none is trustworthy, both nodes reset to nominal learning
state. Any rejected or I/O-failed rollback also emits and latches a safe stop: the motor node
clears the current intent and rejects new predictions until a successful rollback or restart.
Nominal runtime reset is performed before best-effort checkpoint-file cleanup, so an `unlink`
failure cannot leave rejected gains active. The `reviewed` fields are strict transport
requirements, not a substitute for a real review or an independent safety evaluator.

Learning status, revision outcomes, channel gains and channel update counts appear on
`/neurosafe/fusion_status`; motor learning status appears on `/neurosafe/status`.

## 7. Scientific and safety boundary

- PhysioNet cue labels are annotations from a visually cued motor-imagery task. They are not
  continuous measurements of a person's intention to control this robot.
- The EEG recordings do not contain synchronized robot lidar, obstacle or motion telemetry.
  Those signals are generated independently by the Gazebo world.
- The 0.4-second playback interval is selected for demonstration. It is not the EEG window
  duration, original cue timing, or measured control latency.
- The software runs in simulation. Do not connect this demonstration to physical actuators
  without a separately reviewed hardware adapter, watchdog, independent emergency stop,
  measured braking limits, and an approved validation protocol.
- This project is a research prototype, not a medical device or a certified safety system.
