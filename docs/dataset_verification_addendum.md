# Dataset verification addendum: hands-only milestone

This addendum records the datasets selected for the low-cost, bilateral hand-level NeuroSafe milestone. Each source has a separate task and label space. Do not pool recordings from different datasets into one training array.

## 1. Primary dataset: MILimbEEG / NEMAR nm000328

- NEMAR record: https://www.nemar.org/dataset/nm000328
- Dataset DOI: https://doi.org/10.82901/nemar.nm000328
- Original paper: https://doi.org/10.1016/j.dib.2023.109540
- 60 participants, 16 dry EEG channels, 125 Hz, and 4-second trials.
- NEMAR lists a total dataset size of approximately 1.10 GB and a 0.5 GB downloadable ZIP archive.
- Event labels include baseline eyes open (beo), left-hand closing (clh), right-hand closing (crh), four foot-movement classes, and rest.
- The first NeuroSafe classifier uses only three motor-imagery classes: rest, left-hand closing, and right-hand closing.
- MOABB's MILimbEEG adapter exposes motor-imagery recordings. Do not mix motor-execution data into the first intent-decoding experiment.
- Use MOABB 1.7.2 or later and pass only the participant IDs needed for the experiment. The current MOABB adapter may download the complete approximately 0.5 GB compressed source archive on the first run; it then loads only the requested participants and reuses the local cache under `.cache/milimbeeg/`. Do not upload data to GitHub or Google Cloud Storage.
- The NEMAR metadata lists two participants with amputations. This is not enough for a representative clinical or amputee-performance claim.
- License: CC BY 4.0. Cite the dataset and original paper in all research outputs.

## 2. Existing and supporting hand-laterality datasets

### PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB)
- 109 volunteers, 64 EEG channels, 160 Hz.
- The current NeuroSafe baseline uses the appropriate imagined unilateral fist runs (4, 8, and 12) for left/right imagery.
- Event meanings depend on run context. Never map T1/T2 without checking the run.
- Retain the existing 10-participant pilot as a reproducible baseline, not as a final estimate across all participants.
- Dataset: https://physionet.org/content/eegmmidb/1.0.0/

### BCI Competition IV-2a / BNCI 2014-001
- 9 participants, 22 EEG plus 3 EOG channels, 250 Hz, two sessions.
- Four imagery classes: left hand, right hand, feet, and tongue.
- The current hand-only benchmark uses labelled training files A01T.gdf through A09T.gdf and events 769 (left hand) and 770 (right hand).
- Event 1023 marks a rejected trial. Record exclusions and reasons.
- The unlabelled evaluation-session files are not used for supervised fitting or scoring.
- Official download: https://www.bbci.de/competition/iv/download/
- Dataset description: https://www.bbci.de/competition/IV/desc_2a.pdf

## 3. Secondary hand-movement dataset: MOVING2024

- NEMAR record: https://www.nemar.org/dataset/nm000293
- Paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11359383/
- 11 healthy participants, 32 dry EEG channels at 500 Hz, one session each.
- Right-hand movement classes: rest, open/close, wrist rotation, and finger tapping.
- Includes separate motor-imagery and motor-execution phases and synchronized Virtual Glove hand-kinematic tracking.
- The current milestone uses only right-hand open/close and right-wrist rotation. Finger tapping is excluded.
- Use motor-imagery epochs for intent decoding; keep execution separate.
- The movement order is fixed within blocks. Random trial-level splitting alone does not remove order confounding.
- The dataset is right-hand only. It does not validate left-hand open/close or left-wrist rotation.
- The NEMAR download page lists an archive of approximately 0.3 GB.
- License: CC BY 4.0.

## 4. Deferred finger datasets

### CMU individual-finger EEG-BCI
- Dataset DOI: https://doi.org/10.1184/R1/29104040
- Paper: https://doi.org/10.1038/s41467-025-61064-x
- Approximately 502.77 GB and licensed CC BY-NC 4.0.
- Right-hand thumb, index, middle, and pinky only.
- Not required for hand-level control. Do not download or process it in the current milestone.

### Random and Sequential Order Finger Motor Imagery / NEMAR on008446
- Five finger cue classes in a separate imagery protocol.
- Not required for hand-level control. Do not download or process it in the current milestone.

## 5. Experiment-to-dataset mapping

| Experiment | Primary data | Valid output claim |
|---|---|---|
| Bilateral hand closing intent | MILimbEEG | Participant-disjoint classification of rest, left-hand closing, and right-hand closing on the tested participants |
| Left/right hand imagery comparison | PhysioNet EEGMMIDB | Hand-laterality performance on the selected PhysioNet runs |
| Independent laterality benchmark | BCI IV-2a | Left/right hand imagery performance on the labelled training participants |
| Right-hand open/close and wrist rotation | MOVING2024 | Recognition of the dataset's supported right-hand movement classes |
| Whole-hand virtual pose | NeuroSafe digital twin | Deterministic simulated hand movement driven by approved semantic actions; not a physical prosthesis result |
| Independent finger control | Deferred | No current claim |

## 6. Required pre-training verification

For every selected dataset version:
1. Record the dataset version, DOI, license, and citation.
2. Inspect participant/session metadata, event markers, and channel types.
3. Verify sampling frequency, channel order, units, reference, and missing-channel handling.
4. Count trials per participant, session, condition, and class.
5. Keep motor imagery and motor execution separate.
6. Check sequence order and class imbalance.
7. Split by participant before model fitting, threshold selection, or overlapping-window generation.
8. Save the dataset manifest and loader-validation output with each experiment.
9. Record exclusions and reasons.
10. Do not infer independent finger, left-hand gesture, or continuous trajectory labels absent from the source data.

## 7. Sources

- MILimbEEG NEMAR record: https://www.nemar.org/dataset/nm000328
- MILimbEEG original paper: https://doi.org/10.1016/j.dib.2023.109540
- MOABB MILimbEEG adapter: https://moabb.neurotechx.com/docs/generated/moabb.datasets.MILimbEEG.html
- PhysioNet EEGMMIDB: https://physionet.org/content/eegmmidb/1.0.0/
- BCI IV-2a: https://www.bbci.de/competition/iv/download/
- MOVING2024 NEMAR record: https://www.nemar.org/dataset/nm000293
- MOVING2024 paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC11359383/
