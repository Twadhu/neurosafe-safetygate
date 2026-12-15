# Changelog

## Unreleased

- Channel timing: preserve source timestamps, reject stale, duplicate and out-of-order frames, and
  bound the spiking-brain evidence buffer. In live ROS, the parser and brain use the active SafetyGate
  command timeout (500 ms by default); invalid or empty frames clear buffered evidence and cause an
  immediate fail-safe stop. Share rear-scan freshness validation across ROS nodes. See
  `tests/test_channel_timing.py`.

- Add patch 2 (Gazebo / ROS 2 wiring and terrain): a rear lidar (`/scan_rear`) and a bounded reverse
  manoeuvre for `BACK` (`reverse_mps`; refused without fresh rear clearance, also in the standalone
  `safety_gate` node); a `channel_hub` node and `/neurosafe/channel_readings` topic that feed the
  multichannel spiking brain in the 3D scene, with per-source gate thresholds (`GuardedGate(channel_gate=...)`);
  `neurosafe/terrain.py` (asphalt, mud, slippery, water, bump, pothole), a `TerrainEstimator` that infers the
  surface from commanded versus measured motion, a one-sided `TerrainPolicy`, a simulated ground sensor,
  `terrain_study`, a generated terrain world and launch arguments. Simulation only: surface effects are
  injected by the node, voice and throat are simulated, nothing was tested on a person. See `docs/terrain.md`.

- Fix the ROS 2 Jazzy telemetry bridge exception import, add responsive live cockpit cards and
  full-width 3D scene, distinguish measured velocity from commanded velocity, and update
  dashboard dependencies and Streamlit width APIs.

- Add phase 2: `ContextLibrary` infers body context from prediction error (no floor marker) with
  recall, novelty creation, merging, stall detection and a bounded checkpoint; add
  `PredictiveMotorController`, a forward model, and an opt-in `predictive_clearance` mode that sweeps
  clearance on predicted physical motion (off by default, earlier results unchanged).
- Add a hidden-context shift benchmark with five families, disjoint development/final seeds,
  paired bootstrap statistics, over-speed and prediction-error metrics, a cross-mission memory
  transfer study and a zero-traction stall trial. See `reports/phase2_predictive_motor_intelligence_2026-12-08.md`.
- Add an actuator-inertia stress test (phase 2b): `Dynamics` (acceleration, braking and turn limits),
  a hidden "popup" hazard, a braking-aware clearance check, a stopping-distance speed governor, an
  optional sight-distance speed cap, and `inertia_study`. Controllers stay inertia-unaware by
  default, so earlier results are unchanged. See `reports/phase2b_inertia_stress_2026-12-08.md`.
- Add margin-keeping stops (`stop_margin_m`), a one-sided online `BrakeEstimator` and a start-up
  `calibrate_braking` test; the inertia study now runs five controller beliefs on held-out seeds
  3000-3019. See `reports/phase2c_braking_margin_2026-12-08.md`.

- Add a bounded recovery manoeuvre inside the safety margin (phase 2d). `SafetyGate` gets an opt-in
  `recovery_enabled` path (off by default) that lifts the obstacle hard stop only for a slow move
  that never gets closer and ends farther; `MotorController(recovery=True)` brakes, retreats and hands
  control back at 0.43 m; `recovery_study` runs it on fresh seeds 5000-5019. A NaN obstacle distance is
  now a hard stop. See `reports/phase2d_recovery_margin_2026-12-08.md`.

- Add phase 3: save/load of the contextual motor memory (`embodied/checkpoint.py`, checksummed, atomic,
  size-capped, cold start on any rejected file), the ROS motor node can now run the contextual controller
  (`controller_kind`, `context_checkpoint_path`, `enable_recovery`; defaults unchanged), and a recorded-EEG
  steering x context study on fresh seeds 6000-6014 (`python -m neurosafe.embodied.eeg_closed_loop`).
  See `reports/phase3_eeg_context_memory_2026-12-08.md`.

- Restrict learned motor selection to the authorized external intent; credit only the winning spiking neuron, and clear pending credit on confirmed HOLD and body-context transitions.
- Apply the independent EEG quality veto to both benchmark policies and exclude rejected trials from final research-model fitting.
- Expand paired simulator CI to 100 missions and add aggregate and per-scene safety/completion metrics; add a 30-participant recorded PhysioNet study workflow.

- Add a seeded paired embodied-simulation ablation to compare adaptive-spiking motor control with reward-modulated plasticity enabled versus disabled, including per-run skill weights and outcome deltas.

- Add multi-trial REST-block adaptation for robust EEG feature centre and scale, with bounded log-scale updates, quality/REST confirmation gates and extreme-scale-drift rejection.

- Add bounded reward-modulated eligibility-trace plasticity to the adaptive-spiking motor selector; reinforce motor skills from fresh waypoint progress and heading feedback, discard pending traces on safety stops, and expose per-skill weights in the ROS telemetry and live dashboard.

- Add multiscale motor-cortex EEG features using 8-13 Hz and 13-30 Hz activity across three
  cue-aligned temporal windows, with left/right sensorimotor channel contrasts.
- Add a two-stage REST/movement then LEFT/RIGHT decoder with participant-separated model
  selection, independent false-motion and wrong-direction threshold calibration, model-family
  comparisons, held-out participant reports and research-only joblib artifacts.
- Add a separate MILimbEEG hierarchical benchmark entry point and a manual real-data training
  workflow. Keep PhysioNet and MILimbEEG results separate and do not pool incompatible protocols.
- Strengthen threshold calibration with two held-out calibration participants per fold instead
  of one, keeping both calibration participants separate from model selection and final testing.
- Add robust participant-specific REST median/MAD normalization with a selectable calibration
  budget, excluding calibration trials from every scored split.
- Add bounded online REST-baseline drift updates gated by external REST confirmation and signal
  quality, with outlier rejection and a recalibration-required state.
- Add an explicit HOLD-first EEG decision layer with independent movement and direction
  thresholds, signal-quality and recalibration vetoes, and exported decision reasons.
- Add a per-window EEG amplitude/flatline screen, exclude poor-quality trials from training and
  calibration, and force HOLD on poor-quality held-out trials with participant-level reporting.
- Calibrate operating thresholds against the worst calibration participant rather than only
  the mean, and report worst-participant held-out risk and minimum movement coverage.
- Feed the gate-approved quantised LEFT / RIGHT EEG rate into the preferred motor-candidate
  score, and publish the recorded EEG probability-to-event code plus live SpikeSelector
  candidate scores, encoded levels, membrane potentials, fired skill neurons and selected cell.
- Add live velocity-command vectors, nearest LiDAR obstacle highlighting, swept-path clearance,
  independent input/motion SafetyGate telemetry and a gate-state timeline.
- Segment adaptive body-model history into before, during and after the Gazebo low-gain zone;
  add phase summaries and clearly distinguish software rate coding from biological neural data.
- Improve the live cockpit's ROS 2 sensor compatibility with sensor-data QoS and a dedicated
  background executor; add predicted-versus-measured body-motion telemetry and charts, active
  low-gain zone highlighting, and per-stream freshness diagnostics.
- Added a visible Gazebo actuator-gain disturbance zone with separate forward/turn scales;
  the adaptive body model switches context and learns from odometry as the robot crosses it.
- Validate ROS 2 EEG payloads, odometry quaternions and LiDAR scan quality before motion control;
  project every valid near-field beam, inflate points to cover the Gazebo wheel footprint, and
  expose sensor freshness, EEG uncertainty and motor telemetry.
- Connected the Safety Intelligence Lab's three-class recorded EEG export (REST / LEFT / RIGHT)
  to ROS 2, the event-driven spiking motor selector, the adaptive body model and the 3D Gazebo robot.
- Added participant selection, probability validation, legacy two-class CSV compatibility,
  and an explicit STOP when an EEG replay ends.
- Added an export for the exact SafetyGate configuration used by the recorded EEG experiment.
- Documented the separation between recorded EEG evidence and simulated Gazebo lidar context.
- Updated the project overview and architecture to distinguish the primary event-driven embodied
  motor controller from the supplementary EEG replay and upper-limb research paths.

- Add an assistive-wheelchair platform profile (`neurosafe.wheelchair`, `config/wheelchair.json`,
  launch argument `profile:=wheelchair`): slower planner limits, enforced acceleration and braking
  limits, a stopping margin and a longer EEG-input gate distance. It never changes the decoder or
  the confidence thresholds, and a profile can only make a gate configuration stricter. Without a
  profile every earlier result is unchanged. NeuroRobotics stays the project name; the chair is a
  secondary application. See `docs/ros2_gazebo.md` section 6b.

- Harden the SafetyGate (`docs/safety_gate_hardening.md`): a NaN or far-future timestamp is now a
  hard stop and non-finite config values are rejected (a seeded fuzz test found the gate treated
  them as fresh and safe). Add opt-in `GuardedGate` with temperature calibration, k-of-n
  confirmation and a latching stream health monitor, a randomised property test suite and fault
  injection tests. The guards can only add stops; defaults add nothing. Launch arguments
  `gate_temperature`, `gate_confirm_required`, `gate_confirm_window`, `gate_health_monitor`,
  `gate_health_flip_limit`.

- Multi-channel spiking brain (`docs/multichannel_brain.md`): a leaky integrate-and-fire circuit with
  winner-take-all competition fuses EEG, voice and silent-speech channels, each usable alone.
  New `Command.BACK` (gate needs a rear distance, 0.50 m margin, slower), per-source gate policy
  (`PolicyGate`), simulated voice / silent-speech channels, a longitudinal EEG mode
  (forward / back from imagery), a fusion study with matched-false-motion curves, and a
  negative result for learned channel trust. Not yet wired into ROS / Gazebo.

## 1.0.0

- Added nested participant isolation for confidence-threshold selection.
- Added a reproducible comparison of log-variance logistic regression and CSP-LDA.
- Added a real-EEG results view to the Streamlit dashboard.
- Added shared control that blends EEG steering with lidar-gated forward motion.
- Added a fail-closed lidar rule and prediction-stream watchdog to the ROS node.
- Added an auditable experiment manifest and formal acceptance-test document.
- Expanded the automated suite to 36 tests while retaining the coverage gate.
- Promoted the project to a complete research-software prototype.

## 0.3.0

- Corrected left/right motor-imagery runs from 6, 10, 14 to 4, 8, 12.
- Downloaded and evaluated 450 real PhysioNet trials from 10 participants.
- Added leave-one-participant-out evaluation with explicit identity isolation.
- Added participant-level accuracy, calibration, coverage, and safe-stop reports.
- Added real-EEG prediction replay for ROS 2.
- Added a live lidar-aware SafetyGate ROS node publishing safe velocity commands.
- Added a Gazebo Harmonic differential-drive world with lidar and obstacles.
- Added ROS-independent command mapping tests and expanded the suite to 27 tests.

## 0.2.0

- Added reproducible scenario generation separated from evaluation.
- Added risk-coverage threshold sweeps on identical scenarios.
- Added expected calibration error and multiclass Brier score.
- Added coverage, selective accuracy, false-rejection, and weighted-risk metrics.
- Added a deterministic differential-drive robot simulator with collision handling.
- Added calibrated CSP + LDA EEG evaluation fields.
- Expanded the dashboard into safety, threshold, robot, and audit views.
- Expanded automated tests and added a coverage quality gate.
- Added machine-readable CSV and JSON research outputs.

## 0.1.0

- Added the three-state SafetyGate decision engine.
- Added synthetic direct-control versus SafetyGate comparison.
- Added a subject-specific PhysioNet CSP + LDA baseline.
- Added the first Streamlit dashboard and automated tests.
