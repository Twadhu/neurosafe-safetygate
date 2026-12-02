# MILimbEEG setup guide for NeuroSafe

## 1. Why this dataset is selected

MILimbEEG is the primary data source for the first bilateral hand-level experiment. It contains separate motor-imagery labels for left-hand closing, right-hand closing, and rest.

- NEMAR ID: `nm000328`
- Version: `v1.0.0`
- Participants: 60
- EEG channels: 16 dry electrodes
- Sampling rate: 125 Hz
- Trial duration: 4 seconds
- Complete dataset size shown by NEMAR: approximately 1.10 GB
- NEMAR ZIP archive: approximately 0.5 GB
- License: CC BY 4.0
- Dataset DOI: https://doi.org/10.82901/nemar.nm000328
- Original paper: https://doi.org/10.1016/j.dib.2023.109540

Dataset page: https://www.nemar.org/dataset/nm000328

## 2. What NeuroSafe reads

The dataset has eight event labels. The first NeuroSafe experiment deliberately uses only:

| Source label | NeuroSafe class | Meaning |
|---|---|---|
| `rest` | `REST` | Rest between tasks |
| `clh` | `CLOSE_LEFT_HAND` | Imagined left-hand closing |
| `crh` | `CLOSE_RIGHT_HAND` | Imagined right-hand closing |

The first experiment excludes:
- `beo`: baseline eyes-open condition.
- Foot movement classes.
- Motor-execution recordings.

The loader uses the motor-imagery recordings exposed by MOABB. Motor execution is not mixed into the training or test set.

## 3. Install the optional dataset tools

Use Python 3.11 or later for the current MOABB release.

From the repository root:

```powershell
python -m pip install -e ".[eeg,datasets]"
```

This installs the existing EEG stack and MOABB 1.7.2 or later.

## 4. Run a small participant subset

Start with five participants:

```powershell
neurosafe evaluate-milimbeeg --subjects 1-5
```

The default output folder is:

```text
artifacts/milimbeeg_hand_control/
```

To use a different subset and output folder:

```powershell
neurosafe evaluate-milimbeeg --subjects 1-10 --data-dir .cache/milimbeeg --output-dir artifacts/milimbeeg_hand_control
```

The command passes only the selected participant IDs to the evaluation. Important: the current MOABB MILimbEEG adapter uses the original source archive, so the first run may download the complete approximately 0.5 GB compressed archive, even when only five participants are evaluated. It is cached locally and reused on later runs. The loader pins the process to the NEMAR provider so it fails rather than silently falling back to a separate upstream download.

The downloaded files are cached locally under `.cache/milimbeeg/`. This folder is ignored by Git. The raw dataset is not uploaded to GitHub or Google Cloud Storage. No Google Cloud project or paid service is required to run this experiment.

## 5. Evaluation method

The command performs leave-one-participant-out evaluation. For each test participant:
1. A separate participant is held out for confidence-threshold selection.
2. The remaining participants are used to fit the validation model.
3. The threshold is selected using validation data only.
4. A fresh model is fitted on all non-test participants.
5. The held-out participant is evaluated once.

The baseline uses:
- 8-30 Hz band-pass filtering.
- 4-second epochs from the labelled trial onset.
- Channel-wise log-variance features.
- StandardScaler.
- Class-weighted Logistic Regression.

The model reports:
- Accuracy, balanced accuracy, and macro-F1.
- Movement coverage.
- False movement during rest.
- Wrong-hand rate.
- Per-participant results and trial-level predictions.

These are offline dataset results. The saved model is a research artifact, not a deployable controller: a separate calibration set is required to select its operating threshold. These results are not live control, clinical validation, or physical prosthesis performance.

## 6. How to interpret the result

A correct class prediction is not yet a physical hand movement. In the planned hybrid architecture:
- `REST` maps to `HOLD`, not to opening or closing the hand.
- `CLOSE_LEFT_HAND` requests a bounded left-hand grasp pose.
- `CLOSE_RIGHT_HAND` requests a bounded right-hand grasp pose.
- Low-confidence, invalid, or stale predictions must be held or rejected by the SafetyGate.
- The local joint controller moves all fingers together through a predefined whole-hand grasp synergy. Independent finger decoding is deferred.

The dataset lists only two participants with amputations. Do not use this dataset alone to claim clinical or representative amputee validation.

## 7. Citation and license

Asanza, V., Montoya, D., Lorente-Leyva, L. L., Peluffo-Ordonez, D. H., & Gonzalez, K. (2023). MILimbEEG: A dataset of EEG signals related to upper and lower limb execution of motor and motor imagery tasks. *Data in Brief*, 50, 109540. https://doi.org/10.1016/j.dib.2023.109540

The NEMAR v1.0.0 dataset record is licensed CC BY 4.0. Include attribution and the dataset citation in research reports. The dataset files are not part of the MIT-licensed NeuroSafe code repository.
