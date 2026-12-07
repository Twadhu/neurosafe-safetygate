# Embodied motor learning evidence, 2026-12-07

## Paired within-mission plasticity ablation

[CI run 47915386397](https://github.com/Twadhu/neurosafe-safetygate/actions/runs/47915386397)

Five scenes, ten seeds, 50 matched pairs. Both arms completed 50/50 missions, with zero
collisions and zero clearance-margin violations. Mean completion time was 13.628 s in both
arms. The enabled arm made 2,526 plasticity updates; the disabled arm made zero.
All 50 paired completion times were unchanged. This establishes activity of the learning
rule, not a performance advantage.

## Exploratory cross-mission memory study

[CI run 47915866707](https://github.com/Twadhu/neurosafe-safetygate/actions/runs/47915866707)

20 training missions accepted 20 bounded checkpoints. The fixed final checkpoint was
evaluated on five disjoint simulator seeds, across five scenes and four conditions.
All 100 evaluation missions completed without collisions or clearance-margin violations.

| Condition | Mean completion time (s) |
| --- | ---: |
| Cold | 13.300 |
| Body memory | 13.300 |
| Skill memory | 13.088 |
| Combined memory | 12.904 |

Combined memory reduced the mean time by 2.98% in this exploratory evaluation. Route-blocked
missions improved from 16.36 s to 14.40 s, but the combined-disturbance scene regressed
from 16.40 s to 17.54 s. No claim of universal improvement is justified.

These exploratory seeds are subsequently treated as validation seeds, not final test evidence.
The validation-gated study selects a global policy with a pre-final-test 5% per-scene slowdown
limit and tests on five new seeds. See the current CI artifact for that separate result.

## Recorded EEG study

The initial [30-participant run](https://github.com/Twadhu/neurosafe-safetygate/actions/runs/47915544804)
downloaded recorded PhysioNet files but failed because participant 3 had only one
quality-approved REST trial, below the five-trial calibration requirement.
The [restarted study](https://github.com/Twadhu/neurosafe-safetygate/actions/runs/47916030318)
uses explicit eligibility screening, retains an audit of excluded participants, and scores
calibrated and uncalibrated arms on identical non-calibration trials. Its results are conditional
on the eligible cohort. Do not interpret requested participant count as completed evaluation count.

All motor results are from a synthetic simulator, not physical hardware, clinical outcomes,
or live EEG control. The motor memory feature is not yet integrated into the live ROS controller.
