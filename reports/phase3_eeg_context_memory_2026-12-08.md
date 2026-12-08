# Phase 3: recorded EEG steering x contextual motor memory, 2026-12-08

Simulator only. This is a cue-conditioned replay of recorded PhysioNet EEGMMIDB decisions. It is not
live EEG, not a person driving the robot and not a medical device. Numbers come from
`python -m neurosafe.embodied.eeg_closed_loop` (`artifacts/shift_eeg_context_study.json`), run once
on fresh seeds 6000-6014 with no tuning.

## What was built

1. **EEG x contexts in the simulator** (`embodied/eeg_closed_loop.py`). The simulated operator wants
   to steer toward the next waypoint. Every 2.0 s (the ROS replay period) a recorded trial of the
   matching cue is drawn for a participant, and that trial's recorded policy output (HOLD / LEFT /
   RIGHT) becomes the intent. It stays valid for 0.5 s (the SafetyGate command timeout) and then the
   robot holds until the next decision, exactly like the ROS node. The intent only biases candidates
   that already pass the controller's own safety checks. The `adaptive-spiking` and `contextual`
   controllers are compared on the same missions (3 families x 15 seeds, two body profiles: `ideal`
   and `heavy` inertia with the aware options and recovery). Four recorded policies plus a
   `perfect_decoder` reference (always the operator's wish) and the autonomous controller as baseline.
2. **Save / load of the context memory** (`embodied/checkpoint.py`). Atomic write, schema and version
   check, SHA-256 checksum, 64 KB size cap and strict number/key validation. Any rejected file falls
   back to a cold start; the loader never crashes the controller.
3. **ROS node wired to the contextual controller** (`neuromorphic_motor_node.py`, launch file).
   New parameters: `controller_kind` (`adaptive` default, or `contextual`), `context_checkpoint_path`,
   `checkpoint_save_period_seconds` (30), `enable_recovery` (false). The memory is saved on a timer
   and at shutdown. Defaults keep the previous behaviour.

## Findings (45 missions per cell)

| Policy (ideal body) | Completed | Mean time of completed | Share of decisions that hold |
| --- | --- | --- | --- |
| autonomous | 44/45 | 14.2 s | n/a |
| perfect decoder | 45/45 | 112 s | 0 |
| forced binary (always LEFT or RIGHT) | 12/45 | 199 s | 0 |
| three-class argmax | 2/45 | 207 s | 0.41 |
| three-class with abstention | 0/45 | none | 0.78 |
| always hold | 0/45 | none | 1.0 |

(Adaptive arm shown; the contextual arm is within one mission of it in every row. The heavy body gives
the same ordering: perfect 45/45 at 137 s, forced binary 6-7/45, argmax 2/45, abstention 0/45.)

- **The decoder and the interface decide the outcome; the context memory barely matters.** Even a
  perfect decoder is about eight times slower than autonomous driving (112 s vs 14 s), because one
  0.5 s decision every 2 s lets the robot move a quarter of the time. With today's decoder
  (balanced accuracy near 0.52) almost no mission finishes within 240 s.
- **Safety held throughout.** 0 collisions in all 1,080 missions. Heavy-body autonomous missions
  entered the margin in 7/45 in both arms; recovery brought them out (all 45 completed).
- **The abstention policy is safe but unusable here.** It holds 78% of decisions and the wrong-way
  share is small, but it almost never moves the robot.
- **Why steering accuracy looks below chance (0.28 for forced binary).** The recorded decoder for
  some participants is one-sided: participants 2 and 4 answer LEFT almost always (RIGHT_FIST accuracy
  0.05 and 0.0), participant 7 answers RIGHT almost always. Averaged over cues that is about 50%, but a
  one-sided decoder fails exactly when the robot needs the other side for a long time, and those
  missions run to the time limit and dominate the decision count. Participants with balanced decoders
  (3, 6, 8) completed most missions; the one-sided ones completed none. The metric is decision-
  weighted against the operator's wish at the moment each decision is drawn.
- **Contextual vs adaptive.** Paired on jointly completed missions: autonomous ideal body +0.29 s
  (95% CI 0.09 to 0.52, contextual slightly slower); perfect decoder ideal +0.19 s (CI -1.56 to 1.97),
  heavy -1.6 s (CI -3.48 to 0.24); the rest rest on 2-11 pairs and their intervals include zero or
  are too thin to use. Prediction error is 3-11% lower with contexts (RMSE ratio 0.89 to 0.97), as in
  phase 2. There is no completion-time benefit from the memory here. A warm start from a saved
  memory (checkpoint) lowered contexts created from 1.35 to 0.34 per mission in the earlier transfer
  study and did not change completion time either.

## Limits

- Offline decisions replayed against a modelled operator; the operator model always asks for the cue
  that matches the next waypoint, which a person would not do perfectly.
- The recorded file keeps the top score, not the full probability vector, so the SafetyGate input
  path (entropy and confidence checks) is not re-run in this study.
- Seeds 6000-6014 map to participants by `seed % 10`, so participants 1-5 appear twice as often as 6-10.
- The ROS changes could not be run here (no ROS or Gazebo in the workspace). They compile, and the
  controller factory and the checkpoint code they call are covered by tests; a real Gazebo run is
  still to be done.
- Not evidence of live brain control, of EEG decoding quality beyond the recorded pilot, or of benefit
  to any user.

## Next

Raise the interface throughput before judging the memory: longer valid windows or held steering
after a confident decision, then repeat this study. Improve the decoder for one-sided participants
(per-participant bias calibration) and re-measure.
