# Phase 2: contextual motor memory and predictive control, 2026-12-08

Simulator only. Nothing here is evidence about EEG decoding, physical robots or clinical benefit.
All numbers come from `python -m neurosafe.embodied.shift` (artifacts in `artifacts/shift_*.json`).

## 1. Audit of phase 1 (reproduced locally, 219 tests pass, 90% coverage)

| Finding | Evidence |
| --- | --- |
| Plasticity changes weights but never behaviour | Re-run of the ablation: 50/50 paired times identical, 2,526 updates. Root cause: weights are bounded to 0.75-1.25 and scores are quantised with `round(12 * score)` before spiking, so the ranking rarely changes. |
| The simulator has a ceiling effect | Delivery and sensor-outage give one distinct completion time across all 10 seeds. Seeds only change gains by +-10% and sensor noise by millimetres, so "100 missions" are close to 5 distinct ones. |
| The spiking selector is slower than plain argmax | Combined scene mean time: 18.11 s (spiking) vs 15.46 s (periodic), about 17% slower, with 12.1 vs 7.0 wait ticks. Route-blocked: 16.30 vs 15.78 s. No compute-efficiency measurement exists to offset this. |
| Body context is an oracle | `floor_zone` is a marker supplied by the simulator, and `MotorMemory` only accepts the zones `base` and `marked`. A real robot has no such label. |
| Checkpoint acceptance only checks safety | 20/20 checkpoints "accepted" because the mission was safe, not because it improved anything; the combined scene then regressed 7% even though it was a training scene. |
| Stale gains cause over-speed | After leaving a low-friction patch the model keeps its low gain and over-commands: the true speed reached 0.73 m/s against a 0.44 m/s intended cruise speed (+67%), on 1,132 of the dev-seed ticks. No existing metric shows this. |
| Clearance is checked on the raw command | `guard` and `_candidates` sweep the commanded motion, not the motion the floor will produce (gain x command), so high-gain surfaces are under-estimated. Now opt-in fixed via `predictive_clearance`. |

## 2. What was built

- `ContextLibrary`: infers the body context from prediction error with no marker. It scores stored
  contexts against recent measured motion, recalls one that explains the data, creates a new one
  (after two consecutive unexplained ticks) when none does, merges near-duplicates, refines slowly,
  stays bounded, and latches a stall when commanded motion is not achieved.
- `predict_pose`: the forward model used for the prediction-error metric.
- `PredictiveMotorController`: phase-1 spiking controller driven by the inferred context, with
  clearance checked on predicted physical motion and an optional command cap.
- `MotorController(predictive_clearance=False)`: off by default, so every published phase-1 number
  is unchanged.
- Hidden-context shift benchmark: five families (mud-ice, recurring, blocked-mud, drift, noisy), seeds
  that change gains, boundaries, obstacle placement and actuation noise, and a marker visible only
  to the oracle arm. Seeds 1000-1011 were used once to check defaults (a 12-setting grid moved time and prediction error by under 3% and over-speed ticks by 11%,
  so the defaults were kept rather than tuned); the 20 seeds below (2000-2019) were run once.

## 3. Results on fresh seeds (100 missions per arm)

| Arm | Completed | Collisions | Mean time (s) | Prediction RMSE (mm) | Over-speed ticks | Peak speed (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed | 100 | 0 | 13.75 | 13.71 | 623 | 0.66 |
| Adaptive periodic | 100 | 0 | 11.50 | 10.45 | 1,922 | 0.76 |
| Adaptive spiking (reference) | 100 | 0 | 11.61 | 10.46 | 1,908 | 0.76 |
| Oracle marker (upper bound) | 100 | 0 | 12.17 | 8.47 | 359 | 0.61 |
| **Contextual (new)** | 100 | 0 | 11.76 | 9.87 | 1,193 | 0.77 |
| **Contextual, capped (new)** | 100 | 0 | 13.15 | 9.05 | 876 | 0.68 |

Paired against adaptive spiking (same family and seed):

| Arm | Time delta (95% bootstrap CI) | Faster / slower / same | Prediction error ratio |
| --- | --- | --- | --- |
| Contextual | +0.154 s (0.087 to 0.220) | 15 / 77 / 8 | 0.928 |
| Contextual, capped | +1.536 s (1.451 to 1.620) | 1 / 99 / 0 | 0.841 |
| Oracle marker | +0.558 s (0.489 to 0.629) | 0 / 100 / 0 | 0.828 |

Other results:
- **Stall trap** (zero traction from x = 2 m, 20 seeds): the contextual controller halted safely in
  20/20 within about 5.1 s and commanded 2.25 m. The reference never halted, commanded 27.4 m over
  42 s and made no progress. Across the 600 normal missions there were zero false halts.
- **Cross-mission memory**: a library trained on 60 missions created 0.34 contexts per mission
  against 1.35 cold, but completion time (11.756 vs 11.763 s) and prediction error were unchanged.
  Warm memory removes relearning; it did not improve performance here.
- By family, the context library did not help on `drift` (error ratio 1.005) and was 4.6% worse on `noisy`.

## 4. Honest reading

1. The contextual controller is **not faster**. Completion time is nearly insensitive to body-model
   accuracy in this simulator, and the more accurate the model, the slower the robot (oracle is
   slowest) because a stale model over-commands and accidentally speeds the robot up.
2. What it does improve is model fidelity (-7% prediction error), over-speed exposure (-37%; -54% with
   the cap at a 13% time cost) and a new safety behaviour (stall detection). It recovers about 40% of
   the oracle's prediction gain without a marker.
3. Warm memory and the plasticity rule remain without a measured performance benefit.

## 5. Limits and next steps

Contexts are scalar surface gains in a one-dimensional corridor; the simulator has no momentum, so
stopping-distance hazards are not tested. Next: add inertia and braking so prediction affects safety
margins, drive the controller from the capped speed policy by default only after the time cost is
accepted, evaluate the three-class EEG intent path on top of the contextual controller, then bench-test
on a low-speed physical base. The ROS node can run the contextual controller since phase 3 (not yet run under Gazebo).
