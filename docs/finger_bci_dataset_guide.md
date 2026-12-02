# Deferred research note: CMU individual-finger EEG-BCI

<blockquote>
**DEFERRED: not part of the current NeuroSafe milestone.**

The current project is hands-only at the whole-hand level. Do not download this dataset, add it to the active training pipeline, or spend Google Cloud credit on it. The dataset is approximately 502.77 GB and is licensed CC BY-NC 4.0. Reconsider it only after the bilateral hand-level pipeline has reproducible results and a separate finger-control research decision is approved.
</blockquote>

## Why it is deferred

The dataset is designed for individual right-hand finger control, while the current research target is bilateral whole-hand control. It adds a very large data transfer and a non-commercial license restriction without being necessary for the first research milestone.

- Data DOI: https://doi.org/10.1184/R1/29104040
- Paper: https://doi.org/10.1038/s41467-025-61064-x
- Dataset license: CC BY-NC 4.0
- Reported total size: approximately 502.77 GB
- Participants: 21 selected right-handed participants in the main cohort
- EEG: 128 channels at 1024 Hz
- Finger labels: thumb, index, middle, and pinky of the right hand; no ring-finger class

## Possible future use

If finger-level research is approved later, the published tasks can be studied separately:
- 2-class: thumb versus pinky.
- 3-class: thumb, index, and pinky.
- 4-class: thumb, index, middle, and pinky.

Motor imagery and motor execution must remain separate. The published online results are not NeuroSafe results and must not be presented as cross-participant performance.

## Current alternative

Use MILimbEEG for bilateral left/right hand closing and MOVING2024 for the separate right-hand open/close and wrist-rotation experiment. See [the active dataset plan](dataset_verification_addendum.md).
