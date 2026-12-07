# NeuroSafe EEG personalization and drift adaptation

## Why this exists

Motor-imagery EEG differs substantially between people and can drift between recording sessions.
A classifier trained on one cohort can therefore be uncertain or biased when it meets a new user.
NeuroSafe now provides an explicit REST-baseline calibration path and a bounded online baseline
tracker. The goal is to reduce participant-specific baseline offsets without learning movement
labels from the test user.

## Few-shot REST baseline calibration

Run the benchmark with `--rest-baseline-trials 5` to enable personalization.

For every participant, the first five REST-labelled trials in recording order are used only to
estimate a robust per-feature median and median-absolute-deviation scale. Every feature vector
for that participant is transformed into REST-relative robust units:

```text
z = (feature - REST_median) / max(1.4826 * REST_MAD, 0.05)
```

The five calibration trials are then removed from all model fitting, model selection, threshold
calibration and outer test scoring. Movement labels from the new participant are never used to
adapt the baseline. The same preprocessing rule is applied to fit, model-selection, threshold
calibration and held-out participants.

This is a calibration-assisted generalization experiment, not zero-shot generalization. Always
run a paired comparison with `--rest-baseline-trials 0` using the same participants and task.
Report both results, the number of scored trials, coverage, false movement on REST and wrong
direction. Do not compare runs with different participant cohorts as if they were paired.

At least five REST calibration trials are required by the current adapter. The workflow offers
0, 5 or 10 trials. More calibration trials are not automatically better because they reduce the
number of REST trials available for independent evaluation.

## Bounded online drift adaptation

`RestBaselineAdapter` also supports controlled updates after initial calibration:

- A caller must explicitly confirm that the user is in REST.
- An independent signal-quality check must pass.
- Each update is clipped to a small fraction of the robust baseline scale.
- Non-REST samples, poor-quality samples and extreme outliers are rejected.
- Persistent baseline displacement freezes adaptation and requests a fresh calibration block.

The adapter must not use its own predicted REST label as the sole permission to update. That
would create a feedback loop in which a wrong prediction could gradually corrupt the baseline.
A robot controller must continue to use its independent SafetyGate, watchdog and emergency-stop
path. Baseline adaptation never overrides those safeguards.

## Reproducible paired experiments

Run zero-shot evaluation:

```bash
neurosafe benchmark-eeg-hierarchical --task steering --subjects 1-20 \
  --rest-baseline-trials 0 --output-dir artifacts/eeg_zero_shot
```

Run five-trial REST calibration on the same cohort:

```bash
neurosafe benchmark-eeg-hierarchical --task steering --subjects 1-20 \
  --rest-baseline-trials 5 --output-dir artifacts/eeg_rest_calibrated
```

The same options are available for MILimbEEG. Keep the PhysioNet and MILimbEEG results separate.

## What to inspect

Each benchmark summary records:

- The normalization method and calibration budget.
- The number of calibration trials excluded from scoring.
- The number of scored trials.
- Per-participant calibration metadata.
- The same participant-level metrics used by the hierarchical benchmark.

Compare the paired zero-shot and REST-calibrated runs on:

1. Balanced accuracy and macro F1.
2. False movement rate on REST.
3. Correct movement coverage and held-motion rate.
4. Wrong-direction rate.
5. Participant-to-participant spread, not only the overall mean.

A successful adaptation should improve useful movement coverage without increasing unsafe
commands. The hierarchical threshold selector also enforces the false-motion and wrong-direction
limits per calibration participant, so one person's risk cannot be hidden by another person's score. If it merely lowers errors by holding more often, it has not solved the problem.

## Scientific and deployment limits

The current offline benchmark uses cue-labelled REST trials as a controlled calibration block.
A real deployment would need a clearly instructed neutral period and an independently validated
signal-quality monitor. The current implementation is not a continuous EEG decoder, a clinical
BCI, or a physical-robot safety certification. The final model artifact contains no user-specific
baseline and no deployment thresholds; a new user must be calibrated separately.


## Explicit motor-intent decision layer

The benchmark now uses a separate selective decision function after the two probability models:

1. Reject the trial if an independent signal-quality check fails.
2. Return HOLD if baseline recalibration is required.
3. Return HOLD unless movement probability reaches the motion threshold.
4. Return HOLD unless LEFT/RIGHT direction confidence reaches the direction threshold.
5. Emit LEFT or RIGHT only after both stages pass.

Each HOLD has a recorded reason, such as `movement_not_confirmed`,
`direction_uncertain`, `signal_quality_rejected` or
`baseline_recalibration_required`. The benchmark exports counts of these reasons.

The offline benchmark currently has no independent per-trial signal-quality labels, so its
quality input is marked as available by default. A live integration must provide a validated
quality monitor. The robot-level SafetyGate remains an independent downstream veto.


## Independent signal-quality screen

Every recorded EEG window now receives a lightweight amplitude/flatline screen in MNE SI volts:

- Flag a channel below 0.5 microvolts peak-to-peak as potentially flat.
- Flag a channel above 250 microvolts peak-to-peak as potentially contaminated.
- Reject the window when more than 25% of the selected channels are flagged.

Poor-quality trials are excluded from fitting, model selection, threshold calibration and REST
baseline calibration. They remain in the held-out test stream and must produce HOLD. The summary
reports quality exclusions by participant and the trial export retains the quality fields.

These are transparent engineering heuristics, not universal EEG standards. The screen does not
detect every eye, muscle or line-noise artifact and does not replace a validated signal-quality
pipeline or expert review. Its limits should be tuned and justified for the actual headset.


## Multi-trial baseline and scale adaptation

The adapter now also exposes `observe_rest_block` for controlled updates from a block of
multiple REST feature vectors. Unlike the single-vector `observe_rest` method, this block method
estimates both the robust centre and the robust dispersion:

```text
block_center = median(REST_features)
block_scale  = max(1.4826 * MAD(REST_features), scale_floor)
```

The centre update is clipped to a fraction of the current scale. The scale update is performed
in log space and is also bounded, preventing one block from abruptly changing the feature
normalization. A scale ratio outside the configured range (4x by default, in either direction)
is rejected and does not modify the adapter. Persistent centre displacement still requests
recalibration.

The block method requires at least the configured minimum number of REST trials, an external
`confirmed_rest=True` signal, and an independent `quality_ok=True` decision. Every sample in
the block must already have passed the quality screen. It never uses the model's predicted class
as its own permission to learn.

**Integration boundary:** this is an available adaptation API with unit tests. The current
PhysioNet benchmark uses static few-shot REST calibration, and the ROS 2 replay node receives
recorded classifier probabilities rather than raw EEG windows. The new block updater is not yet
connected to a live EEG acquisition stream. A real-time integration must connect it to a
validated headset stream, external REST confirmation and independent quality monitoring before
it can be described as online EEG adaptation.
