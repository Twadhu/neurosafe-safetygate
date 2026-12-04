# Limb Lab v4 in NeuroSafe Robotics Studio

The original v4 HTML deliverable was a standalone prototype. This implementation runs
inside the Python Robotics Studio in this repository:

```bash
python -m pip install -e ".[dashboard,eeg]"
streamlit run app/robotic_simulator.py
```

Select a source in the Studio sidebar:

| Source | What it does |
| --- | --- |
| **Limb Lab v4: Text commands** | Converts bounded Arabic, English, or Vietnamese arm and hand requests to the existing `SignalSequence`, then runs the original simulator and SafetyGate. Separate up to six explicit movements with «ثم», “then”, or “rồi”. |
| **Limb Lab v4: Joint positions** | Sets shoulder, elbow, wrist, and finger positions on either or both arms of the original 3D model. |
| **Limb Lab v4: Five-class EEG replay** | Inspects one of 60 recorded windows, shows all five class scores and the plotted C3/C4/Cz traces, and explains score/margin rejection. Five stored full-channel windows can be rescored with Python. |

Example: **أنزل ذراعك اليمنى ثم اقبض اليد ثم افتح القبضة**.
The parser carries the previous side forward across explicit steps and rejects missing or
conflicting directions in the first step. It supports up, down, forward, backward, inward,
outward, and raised-forward arm positions, plus hand and selected joint movements.
These are 3D upper-limb controls. The text mode is local and deterministic; audio
transcription and the HTML prototype's leg visualization are outside this port.

## Evidence and command routing

The five-class model was calibrated on S008 runs R04/R06, validated on R08/R10,
and evaluated on R12/R14. The 60 held-out windows yield 32 correct top-class
decisions (53.3%). The original validation-selected score/margin rule accepts 2
correct and 6 wrong movements out of 30 movement cues, and 2 false movement
decisions out of 30 rest windows. The replay distinguishes:

1. The classifier's best-scoring class.
2. Its output after applying score and margin thresholds.
3. The upper-limb command and decision of the existing SafetyGate.

The classifier retains the recorded both-feet class; it maps to HOLD in the
upper-limb simulator. The figures in the Studio describe offline EEG decision
outcomes from one previously calibrated participant. Live EEG and assistive
device operation would require separate validation.

Prototype dataset: Gerwin Schalk, [EEG Motor Movement/Imagery Dataset v1.0.0](https://doi.org/10.13026/C28G6P),
PhysioNet. The dataset is available under the
[ODC Attribution License](https://physionet.org/content/eegmmidb/view-license/1.0.0/).
The included compressed artifact retains the v4 model, 60 recorded score/trace
windows, and five quantized 64-channel examples. The three-channel EEG traces
are shown at 40 Hz after display downsampling; decoding uses the full 160 Hz input.

To rebuild the artifact, organize PhysioNet EDF folders as `S001` through `S010`,
then run `python scripts/train_limb_lab_eeg.py --edf-root PATH/TO/EEGMMIDB`.
Run `pytest tests/test_limb_lab_python.py` to verify the artifact and motion routes.
