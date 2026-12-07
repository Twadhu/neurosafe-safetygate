# NeuroSafe hierarchical EEG training and evaluation

## Research objective

The current one-stage REST / LEFT / RIGHT pilot has a difficult safety/utility trade-off:
the committed ten-participant result reduced false movement on REST but also withheld most
movement trials. This experiment tests a different architecture rather than assuming that a
larger classifier will solve the problem.

The decoder has two independent stages:

1. **Movement detection:** estimate REST versus movement.
2. **Direction selection:** estimate LEFT versus RIGHT only after movement is accepted.

A HOLD can therefore be produced because the signal looks like REST, the movement detector is
uncertain, or the direction decoder is uncertain. The trial report preserves these reasons
through the separate stage probabilities and thresholds.

## Feature expansion

The PhysioNet loader filters each continuous EEG run before extracting cue-aligned windows.
It then computes log-variance features in two motor-imagery bands:

- 8-13 Hz, covering the mu rhythm.
- 13-30 Hz, covering beta activity.

Each band is measured over three consecutive temporal sections of the 1.0-3.5 second cue window.
The feature vector retains motor-cortex channels (including C3, C4 and Cz) and adds left/right
hemispheric contrasts for C3-C4, FC3-FC4 and CP3-CP4 when available. Scaling and classifier
fitting happen inside each training fold, never on the held-out participant.

MILimbEEG uses its own 16-channel, 125 Hz epochs and is evaluated independently. Its class
protocol is REST, left-hand closing and right-hand closing. The two datasets are not pooled:
their channel layouts, acquisition protocols and task definitions differ.

## Model search

The benchmark compares candidate pipelines based on:

- Regularised logistic regression at three regularisation strengths.
- RBF support-vector classification.
- Shrinkage linear discriminant analysis.

The single-stage reference, movement detector and direction decoder select their model families
independently. Candidate scores are the mean participant-level balanced accuracy on two
model-selection participants. The final held-out participant is not used for any selection.

## Participant-separated protocol

For each outer leave-one-participant-out fold:

- Fit participants train all candidate models.
- Two different participants are reserved for model-family selection.
- Two further, separate participants calibrate the operating thresholds.
- The held-out participant is used once for the final test.

At least eight participants are required. Twenty or more are recommended for a broader pilot.
The protocol is stricter than a random trial split and prevents the same participant appearing
in fit, model selection, calibration and test roles within a fold.

## Safety-oriented threshold calibration

The motion detector threshold is selected to maximise mean movement recall while keeping the
worst participant's false motion on REST at or below the declared limit (default 10%).

The direction threshold is calibrated separately to maximise accepted direction coverage while
keeping the worst calibration participant's wrong-direction rate among accepted movement trials at or below the declared limit
(default 20%).

These are research operating targets, not certified safety limits. A low error rate achieved by
holding every trial is not a useful result, so every report includes coverage, held-motion rate,
false movement and wrong-direction rates together.

The single-stage reference is calibrated on the same two calibration participants using the same
false-motion budget. Both policies are then evaluated on the exact same held-out participant.

## Run the experiments

Install the EEG dependencies:

```bash
python -m pip install -e ".[eeg,dev]"
```

Run the PhysioNet steering experiment with a broader cohort:

```bash
neurosafe benchmark-eeg-hierarchical \
  --task steering --subjects 1-20 \
  --output-dir artifacts/physionet_hierarchical_steering
```

The longitudinal task is a separate experiment with its own cue meanings:

```bash
neurosafe benchmark-eeg-hierarchical \
  --task longitudinal --subjects 1-20 \
  --output-dir artifacts/physionet_hierarchical_longitudinal
```

Install the optional MOABB dataset adapter and run MILimbEEG separately:

```bash
python -m pip install -e ".[eeg,datasets]"
neurosafe benchmark-milimbeeg-hierarchical \
  --subjects 1-20 --output-dir artifacts/milimbeeg_hierarchical
```

A manual GitHub Actions workflow named **EEG research benchmark** is also available. It can
run PhysioNet, MILimbEEG or both, select 0, 5 or 10 REST baseline calibration trials per
participant, and uploads the generated reports and model artifacts. See
[the personalization and drift adaptation guide](eeg_adaptation.md).

## Generated artifacts

Each run writes:

- summary.json: protocol, participant list, class counts, model selection, confusion matrices
  and mean / standard deviation of the test metrics.
- participant_results.csv: one held-out result row per participant, including the selected
  models and both calibrated thresholds.
- predictions.csv: trial-level probabilities, actions, thresholds and source provenance.
- hierarchical_eeg_decoder.joblib: final stage models refit on all selected participants after
  outer evaluation.

To test five-trial REST baseline personalization, repeat the same cohort with
`--rest-baseline-trials 5` and a separate output directory. Calibration trials are excluded
from fitting, model selection, threshold calibration and test metrics.

The final joblib artifact deliberately contains no deployment thresholds. Thresholds must be
recalibrated on independent participants before any online evaluation. Do not use the final
artifact to claim an unbiased score on the participants it was trained on.

## Interpretation boundary

This remains an offline, cue-aligned research benchmark. PhysioNet includes visually cued tasks;
the data do not prove continuous intent recognition or conscious STOP intent. MILimbEEG is a
separate hand-closing imagery protocol. Neither dataset includes synchronized robot obstacle
telemetry. A better cross-participant score does not establish online latency, robustness to
session drift, physical-robot performance, medical benefit or certified safety.

The real-data result must be generated and reviewed before making a performance claim. Synthetic
unit-test fixtures only validate the software protocol; they are not EEG training results.


## Signal-quality handling

The feature loaders attach a per-window amplitude/flatline quality flag. Poor-quality windows
are excluded from model fitting, model selection, threshold calibration and REST baseline
calibration. In the held-out test stream they remain visible but the decision layer returns HOLD.
The default heuristic flags channels below 0.5 microvolts or above 250 microvolts peak-to-peak
and rejects a window if more than 25% of selected channels are flagged. These values are
configurable in the quality-screen function and are not universal EEG standards.
