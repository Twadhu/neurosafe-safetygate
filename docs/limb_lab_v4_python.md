# Limb Lab v4 in NeuroSafe Robotics Studio

> **NEXUS scope boundary:** Limb Lab v4 is a supplementary upper-limb simulation prototype. The registered NEXUS project remains the confidence-aware SafetyGate for an assistive mobile robot. This upper-limb simulator is not the primary contest demonstrator, a physical prosthesis, a live EEG decoder or clinical evidence.

The original v4 HTML deliverable was a standalone prototype. Its main functions have been ported into the Python Robotics Studio in this repository:

```bash
python -m pip install -e ".[dashboard,eeg]"
streamlit run app/robotic_simulator.py
```

Select a source in the Studio sidebar:

| Source | What it does |
|---|---|
| **Limb Lab v4: Text commands** | Converts bounded Arabic, English or Vietnamese arm/hand requests into the existing `SignalSequence`, then runs the Python simulator and SafetyGate. |
| **Limb Lab v4: Joint positions** | Sets shoulder, elbow, wrist and finger positions on either or both virtual arms. |
| **Limb Lab v4: Five-class EEG replay** | Inspects 60 recorded windows, class scores and C3/C4/Cz traces. Five stored full-channel windows can be rescored in Python. |

## Separate EEG evidence

The five-class model was calibrated on S008 runs R04/R06, validated on R08/R10 and evaluated on R12/R14. It produced 32 correct top-class decisions from 60 held-out windows (53.3%). The validation-selected score/margin gate accepted 2 correct and 6 wrong movements out of 30 movement cues, and produced 2 false movement decisions out of 30 rest windows.

These are results from one previously calibrated participant and a separate upper-limb task. They must not be pooled with the 450-trial cross-subject baseline or the 900-window mobile-robot steering/abstention experiment.

The simulator retains the five EEG classes, including both-feet imagery, but maps unsupported foot imagery to HOLD in the upper-limb model. Individual finger commands are simulator-authored demonstrations, not independently decoded EEG classes.

## Data and reproducibility

Dataset: Gerwin Schalk, *EEG Motor Movement/Imagery Dataset v1.0.0*, PhysioNet, https://doi.org/10.13026/C28G6P. The dataset is distributed under the ODC Attribution License.

To rebuild the compressed artifact, organize EDF folders as S001 through S010 and run:

```bash
python scripts/train_limb_lab_eeg.py --edf-root PATH/TO/EEGMMIDB
pytest tests/test_limb_lab_python.py
```

Live EEG, audio transcription, leg visualization from the original HTML, physical hardware and clinical operation are outside this Python port.
