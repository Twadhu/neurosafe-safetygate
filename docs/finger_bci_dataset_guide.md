# Dataset Setup: BCI IV-2a and CMU Individual-Finger EEG-BCI

This guide explains how to prepare the two datasets used by the hands-first NeuroSafe research path. The datasets are not included in this repository.

## 1. Install the EEG dependencies

From the repository root:

```powershell
python -m pip install -e ".[eeg]"
```

This installs MNE, SciPy, scikit-learn, and the supporting EEG dependencies.

## 2. BCI Competition IV-2a: left/right hand selection

### Download and place the data

Download the official Dataset 2a GDF archive from:

https://www.bbci.de/competition/iv/download/

Extract the labelled training-session files into:

```text
data/
└── raw/
    └── bci_iv_2a/
        ├── A01T.gdf
        ├── A02T.gdf
        ├── A03T.gdf
        ├── A04T.gdf
        ├── A05T.gdf
        ├── A06T.gdf
        ├── A07T.gdf
        ├── A08T.gdf
        └── A09T.gdf
```

The first implementation uses the T files because they contain the class labels. The E files are not used for supervised training or scoring.

### What the loader does

- Reads the 22 EEG channels and checks the expected 250 Hz sampling rate.
- Uses event 769 for left-hand imagery and event 770 for right-hand imagery.
- Ignores feet (771) and tongue (772) for this binary hand-selection experiment.
- Excludes trials marked with event 1023 when the marker falls within the nominal trial interval.
- Applies an 8-30 Hz band-pass filter.
- Extracts epochs from 0.5 to 2.5 seconds after the cue.
- Evaluates with participant-disjoint folds. One participant is held out for testing and another participant is used only for validation-based confidence-threshold selection.

### Run the hand-selection baseline

```powershell
neurosafe evaluate-hand-selection --data-dir data/raw/bci_iv_2a --subjects 1-9
```

Results are written to:

```text
artifacts/bci_iv_2a_hand_selection/
├── participant_results.csv
├── predictions.csv
└── summary.json
```

The result is a left-versus-right hand-imagery benchmark. It does not test individual fingers.

## 3. CMU individual-finger EEG-BCI dataset

### Dataset identity

**Title:** EEG-BCI Dataset for Real-time Robotic Hand Control at Individual Finger Level  
**Authors:** Yidan Ding and Bin He  
**Data DOI:** https://doi.org/10.1184/R1/29104040  
**Paper:** https://doi.org/10.1038/s41467-025-61064-x  
**Data version:** Figshare version 2  
**Data license:** CC BY-NC 4.0  
**Reported download size:** approximately 502.77 GB

The study's main cohort contains 21 right-handed, able-bodied participants selected after screening. Sixteen of them completed additional sessions. EEG was recorded using 128 channels at 1024 Hz.

The study uses the dominant right hand and four labelled fingers:
- 1: Thumb
- 2: Index
- 3: Middle
- 4: Pinky

There is no ring-finger class in this dataset. The published experiments include:
- 2-class: thumb versus pinky (labels 1 and 4).
- 3-class: thumb, index, and pinky (labels 1, 2, and 4).
- 4-class: thumb, index, middle, and pinky (labels 1, 2, 3, and 4).

The data includes motor imagery (MI), motor execution (ME), offline sessions, online sessions, and real-time decoding outputs. NeuroSafe keeps MI and ME separate.

### Important size and license warning

The dataset is approximately 502.77 GB. Do not upload it to GitHub or put it inside a commit. The repository already ignores `data/raw/`, so the data stays on the local machine.

The data license is CC BY-NC 4.0, which is non-commercial. This is separate from the MIT license of the NeuroSafe code and the separate MIT license of the authors' example decoding code. Do not use this dataset in a commercial product or commercial model-training workflow unless you obtain the required permission or a suitable license from the rights holder.

### Expected folder layout

Download and extract the Figshare dataset, then place its participant folders under:

```text
data/
└── raw/
    └── finger_bci/
        ├── S01/
        │   ├── ...Imagery/
        │   ├── ...Movement/
        │   ├── ...Imagery_Sess01.../
        │   └── ...Movement_Sess01.../
        ├── S02/
        └── ...
```

Keep the original participant and task folder names. The loader searches for `S01` through `S21`, and selects folders containing `Imagery` for MI or `Movement` for ME. It recognizes `SessNN` in online-session folder names.

The MATLAB files are expected to contain:
- `eeg.data`: channels-by-samples EEG signal.
- `eeg.fsample`: sampling frequency.
- `event`: event records containing `type`, `sample`, and `value`.
- `Target` events identify the finger label.
- `TrialEnd` events identify the end of each trial.

### Inspect the downloaded data

This command reads event metadata only. It does not load the large EEG arrays:

```powershell
neurosafe inspect-finger-bci --data-dir data/raw/finger_bci --task MI --subjects 1-21 --session offline --classes 4
```

To inspect all available MI sessions:

```powershell
neurosafe inspect-finger-bci --data-dir data/raw/finger_bci --task MI --subjects 1-21 --session all --classes 4
```

To inspect the published three-class task:

```powershell
neurosafe inspect-finger-bci --data-dir data/raw/finger_bci --task MI --subjects 1-21 --session offline --classes 3
```

The inspection output reports files, participants, and target counts by finger. It does not train a model.

### Python loader interface

```python
from neurosafe.finger_bci_dataset import (
    iter_finger_bci_trials,
    iter_finger_bci_windows,
)

trials = iter_finger_bci_trials(
    "data/raw/finger_bci",
    task="MI",
    subjects=range(1, 22),
    session="offline",
    class_count=3,
)

windows = iter_finger_bci_windows(
    trials,
    window_seconds=1.0,
    step_seconds=0.125,
    output_sampling_rate_hz=100.0,
)

first_window = next(windows)
print(first_window.finger, first_window.signal.shape)
```

The trial iterator loads one MATLAB file at a time to avoid reading the entire dataset into memory. It applies common-average reference to each trial. The window iterator uses 1-second windows and 125 ms steps by default, then resamples each window to 100 Hz.

**Preprocessing boundary:** this loader currently performs file discovery, event parsing, trial extraction, common-average reference, segmentation, and resampling. It does not yet reproduce the full paper's filtering, z-scoring, EEGNet training, online fine-tuning, or robot-feedback pipeline. Those steps must be implemented and validated separately before claiming a reproduction.

## 4. Research interpretation

The paper reports 80.56% online accuracy for its two-finger motor-imagery task and 60.61% for its three-finger task after subject-specific training and fine-tuning. These values are published study results, not NeuroSafe results or cross-participant generalization targets.

The study's selected participants had prior BCI experience and passed an offline screening step. NeuroSafe must report:
- Participant-disjoint performance separately from within-participant fine-tuning.
- MI separately from ME.
- Binary, three-class, and four-class tasks separately.
- Per-participant results and the calibration data used.
- Accuracy, coverage, false activations, stability, and end-to-end latency.

Do not claim bilateral detailed finger decoding from this right-hand-only dataset. It is used for finger-level decoder research on the dominant right hand. Bilateral gesture control requires left-hand evidence from another dataset or a new approved data-collection study.

## 5. Required citation

Ding, Y., Udompanyawit, C., Zhang, Y., & He, B. (2025). EEG-based brain-computer interface enables real-time robotic hand control at individual finger level. *Nature Communications*, 16, 5401. https://doi.org/10.1038/s41467-025-61064-x
