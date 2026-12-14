# SafetyGate hardening

This page records what was found, what was added, and what did **not** help, with the numbers.
All of it is simulation and offline evaluation: no live EEG, no person driving, no patients, and
nothing here is a certified safety system.

## 1. Holes found by randomised testing (fixed, on by default)

A seeded fuzz test (20,000 random predictions, contexts and configurations) found real gaps:

| Input | Before | Now |
| --- | --- | --- |
| `created_at` is NaN, or `now` is NaN | accepted as fresh (`NaN > timeout` is false) | hard stop `invalid_timestamp` |
| `created_at` far in the future | accepted as fresh, forever | hard stop `timestamp_in_future` (beyond 0.05 s of clock skew) |
| `minimum_obstacle_distance_m` is NaN in the config | `validate()` passed and the obstacle check was silently off | config rejected |
| `command_timeout_ms` NaN, `normal_speed_mps` NaN or not positive | accepted | config rejected |

The ROS adapter already refused such input on the ROS path; the gate itself did not, so the
Python API, the command line and a hand-written config were exposed. Every existing test still
passes with the stricter checks.

## 2. Opt-in guards (`neurosafe.guard.GuardedGate`)

`GuardedGate.evaluate` has the same signature and result type as `SafetyGate.evaluate`. With no
guard enabled it returns exactly what the plain gate returns. Calibration can restrict or stop a command. The original gate sets the upper bound on speed and permission. Confirmation and stream health can add stops.

* **Calibration** (`neurosafe.calibration`): a temperature fitted on held-out people. It never
  changes which class is highest.
* **Confirmation** (`PersistenceRule(required, window)`): a motion command must win `required`
  of the last `window` gate decisions, the latest included.
* **Health monitor** (`neurosafe.health`): stops, and stays stopped until five clean predictions
  have passed, on: a timestamp that goes backwards or into the future, latency over budget, a gap
  of more than 3 s, a command that changes more than 4 times in 4 s, six identical probability
  vectors in a row (frozen decoder), or a mean entropy over 20 windows outside 0.02-0.97.

ROS: launch arguments `gate_temperature`, `gate_confirm_required`,
`gate_confirm_window`, `gate_health_monitor` and `gate_health_flip_limit` (defaults add nothing).

```bash
ros2 launch neurosafe_ros neurosafe_gazebo.launch.py ... gate_temperature:=1.23 gate_health_monitor:=true
```

Confirmation is meant for a stream of overlapping windows. In the guided replay every decision is
an independent recorded trial, so asking for 3 matching decisions in a row rarely passes there;
use it on a real window stream. The health monitor's flapping check also fires on the guided replay: with a three-class decoder
that is right about 46% of the time and rows drawn independently, the command changes on about two of
three steps, so the default limit (4 changes in 4 s) kept the chair stopped 88% of a 90 s Gazebo run
(0.58 m travelled). The check is meant for a coherent live stream; for replay raise
`gate_health_flip_limit` (for example 99). With it raised the same run behaved like the run without
the monitor (3.1 m in 90 s, closest pole 0.77 m, same as before, no collision). The frozen-decoder check also fires on synthetic
"perfect" test data, where every probability vector is identical; that is by design.

## 3. Measured effect of calibration and confirmation

Setup: decoder trained on 10 random source participants (EA + CSP + per-person centring), three
overlapping 2-second windows per trial (0, 0.25 and 0.5 s offsets inside the 2.5 s epoch), temperature and thresholds
chosen on 10 validation people, scored on 10 other people (900 trials). The execute threshold of
each pipeline was chosen so that REST false motion on the validation people was at most 10%.

| Pipeline | threshold | REST false motion (test) | correct steering (test) | wrong steering (test) |
| --- | --- | --- | --- | --- |
| raw, single window | 0.600 | 13.8% | 15.8% | 6.9% |
| calibrated, single window | 0.555 | 13.6% | 16.4% | 6.9% |
| calibrated, 2 of 3 windows | 0.535 | 12.7% | 16.7% | 6.9% |
| calibrated, 3 of 3 windows | 0.520 | 11.6% | 15.3% | 6.4% |

* Calibration did what it is for: expected calibration error 0.101 to 0.064, log loss 1.100 to
  1.069 (temperature 1.23). It did **not** raise correct steering at the same false-motion level.
* Calibration plus 3-of-3 confirmation lowered REST false motion by 2.2 points (participant-cluster
  bootstrap 95% interval -4.2 to -0.4) with no measurable loss of correct steering (-0.4 points,
  interval -1.8 to +0.9). That is a small but real gain. 2-of-3 was not distinguishable from no change.
* Per-window accuracy of this three-class decoder is about 46%, so the decoder, not the gate, is
  the limit. The gate cannot create information the decoder does not have.

## 4. Hazards and where each is covered

| Hazard | Guard | Test |
| --- | --- | --- |
| NaN, stale or future timestamp | gate hard stop | `test_bad_timestamps_are_a_hard_stop`, fuzz |
| NaN or non-positive config values | `validate()` | `test_config_rejects_non_finite_numbers` |
| Obstacle too close, emergency stop, link loss, blocked command | gate hard stop (unchanged) | fuzz invariants, `test_guard_hard_stops_cannot_be_overridden` |
| Any extra making the gate more permissive | monotonicity property | `test_guard_never_more_permissive_than_the_plain_gate` |
| Frozen decoder | health `frozen_decoder` | `test_health_detects_a_frozen_decoder_and_latches_until_clean` |
| Clock jump, data gap, flapping command, drifting or dead decoder | health monitor | `test_health_detects_clock_faults_gaps_flapping_and_drift` |
| Overconfident probabilities | calibration | `test_temperature_fit_recovers_over_and_under_confidence` |
| One-window false motion | confirmation | `test_persistence_needs_repeated_agreement_and_resets_on_stop` |

## 5. What did not help (kept out of the code)

* **Evidence accumulation in the spiking selector** (a winner-take-all pair integrating decisions
  over time): on 36 missions per cell and 3 decoders it completed 179 of 324 against 198 of 324 for
  the baseline, so it was dropped.
* **Per-person abstention thresholds**: no consistent gain over one global threshold at equal REST
  false motion.
* **Learning from user confirm / undo** (a reward-modulated speed scale per decoder-confidence bin,
  the user answering 0.6 s after each move): 540 closed-loop missions (2 decoders x 2 policies x
  3 user models x 3 families x 15 seeds) gave the same completion within one mission in every cell
  (for example 20/45 against 20/45 with the new decoder, 2/45 against 2/45 with the pilot decoder;
  net -1 and -2 missions out of 180 for a reliable and a noisy user) and 0 collisions either way. The reason is structural: the controller already refuses a steering
  intent that points away from the route, so a wrong decision costs time (the chair waits), not
  motion, and there is almost nothing for a speed scale to correct (only 4.8% of wrong decisions became
  a wrong-way move, against 98.6% of correct ones becoming a move). The useful place for the user's answers is the decoder, not the motor
  layer.

## 6. Limits

The temperature, thresholds and health limits above were fitted or chosen on this one dataset
(PhysioNet EEGMMIDB, imagery runs) and one decoder recipe. Refit on your own held-out people
before using them, and freeze them before reporting results. This is a research prototype, not a
medical device.
