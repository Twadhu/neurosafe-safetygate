# NeuroSafe: When should an EEG decoder leave the robot still?

**Research question.** On participants the model has never seen, does an explicit rest class
plus score-based abstention reduce unwanted movement outputs, and how many correct commands
are lost in exchange? This is an exploratory, offline pilot, not a live control study.

## The two tasks are evaluated independently

| Protocol | PhysioNet imagery runs | Dataset events | Offline replay labels |
|---|---|---|---|
| Steering | 4, 8, 12 | Rest; imagined left fist; imagined right fist | HOLD, LEFT, RIGHT |
| Longitudinal | 6, 10, 14 | Rest; imagined both fists; imagined both feet | HOLD, FORWARD, REVERSE |

`HOLD` means the policy did not emit movement. It is not a consciously intended STOP;
PhysioNet labels rest between cued tasks. FORWARD and REVERSE are chosen replay mappings,
not descriptions of what participants imagined. Do not pool these recordings into a
five-class classifier: in these data the cue meanings depend on the run. Neither policy
talks to ROS 2, Gazebo, or a physical robot.

## How the comparison works

1. Extract a 2.5-second window for every eligible event (1.0 s through 3.5 s after the cue,
   end exclusive). Reject windows crossing the end of an annotation, the next cue, or the
   recording. Filter within each window, then use log-variance in 8-13 Hz and 13-30 Hz.
2. In each outer fold, hold out one entire participant. Use two other participants for
   validation and seven for fitting. Fit scaling and logistic regression on fitting
   participants only. Do not refit the model after threshold selection.
3. Pick one threshold per fold on validation participants only. Search 0.00 through 1.00
   in 0.05 increments plus an always-hold fallback. Of the thresholds whose mean
   false-motion rate on validation rest windows is at most 10%, choose the one with the
   most correct motion on validation; ties favor fewer wrong turns, then fewer rest errors,
   then the higher threshold. Ten percent is an experimental target, not a safety standard
   or a claim about an unseen participant. The score is not a calibrated probability.
4. Compare on the exact same test windows: always hold, forced two-way movement, best
   score from three classes, and three classes plus abstention. The last two use the same
   model. Treat the forced two-way model as a reference, not a representation of all
   binary BCI systems: it is required to issue movement even during rest.

## Executed steering pilot

Participants S001-S010, 900 real EEG windows: 450 rest, 230 left-fist, 220 right-fist.
The table gives mean scores across held-out participants, not confidence intervals or
independent draws from 900 people.

| Policy | False motion on rest | Correct output on motion cues | Wrong direction on motion cues | Held on motion cues |
|---|---:|---:|---:|---:|
| Always hold | 0.0% | 0.0% | 0.0% | 100.0% |
| Forced two-way movement | 100.0% | 54.0% | 46.0% | 0.0% |
| Three classes, best score | 54.7% | 33.1% | 28.0% | 38.9% |
| Three classes with abstention | 14.0% | 12.2% | 9.6% | 78.2% |

Compared with the same three-class model without abstention, the policy reduced false
motion on rest by 40.7 percentage points, but also lost 20.9 points of correct movement.
The policy exceeded the 10% validation target on held-out people on average. Its 36.86%
balanced score is close to the 33.33% always-hold baseline. The defensible finding is a
measurable trade-off, not a usable controller or robust decoding of intent. The model
sees windows aligned to known cues in an offline dataset that includes visual cues;
this does not establish performance in continuous or live use.

## Reproduce and inspect

```bash
python -m pip install -e ".[eeg,dev]"
python -m neurosafe.eeg_commands --task steering --subjects 1-10 --output-dir artifacts/steering
python -m neurosafe.eeg_commands --task longitudinal --subjects 1-10 --output-dir artifacts/longitudinal
python -m pytest tests/test_eeg_commands.py -q
```

The second command needs the separate real runs specified above. It is a supported
experiment, not a reported real-data result. The steering pilot produced
[`summary.json`](../reports/eeg-command-steering-pilot/summary.json),
[`participants.csv`](../reports/eeg-command-steering-pilot/participants.csv), and
[`trials.csv`](../reports/eeg-command-steering-pilot/trials.csv). In the presentation,
the trial file lets you show one matched window where the raw model emits motion and
the gate holds, plus a second window where the gate incorrectly withholds motion.

The next study should lock the operating target in advance, evaluate more unseen people,
and compare this single threshold with a two-stage detector (rest versus motion, then
direction) at the same allowed false-motion rate. A separate live or continuous protocol
would be needed before making claims about intentional stopping or assistive deployment.

Data: [PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0](https://physionet.org/content/eegmmidb/1.0.0/).


## Hierarchical decoder research extension

The next experiment is implemented in [the hierarchical EEG benchmark guide](eeg_hierarchical_benchmark.md). It adds a motor-cortex multi-band, multi-window feature profile and compares a one-stage decoder with a two-stage policy: first REST versus movement, then LEFT versus RIGHT. The two stages have separate validation-only thresholds. The motion threshold is selected under a participant-balanced false-motion budget; the direction threshold is selected under a separate wrong-direction budget. Two participants are used for model selection and two other participants are used for threshold calibration in each fold. The outer test participant is separate from both roles.

The extension is designed to test whether separating movement detection from direction selection improves the safety/utility trade-off. It does not presume that it will. The existing ten-participant pilot remains the only committed real-data result until the new study is run and its generated reports are reviewed.
