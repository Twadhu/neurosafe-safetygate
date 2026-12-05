# Upper-limb interfaces research

This research branch projects voice, text and prerecorded motor-imagery decisions into the
bilateral virtual arms behind the existing SafetyGate. It supports future experiments with
input adapters and robot-specific movement limits. The embodied mobile-robot development
starts from the repository's [main branch](https://github.com/Twadhu/neurosafe-safetygate/tree/main).

## Run the virtual arms

```bash
python -m pip install -e ".[dashboard,eeg,voice]"
python -m streamlit run app/robotic_simulator.py
```

| Input | Trial procedure |
| --- | --- |
| Voice | Choose an input language, record a short clip, choose **Transcribe recording**, review or correct the text, then choose **Replay approved command**. |
| Text | Enter a supported Arabic, English or Vietnamese motion instruction in **Limb Lab v4: Text commands**. |
| Recorded motor imagery | Choose **Limb Lab v4: Five-class EEG replay** and inspect a recorded PhysioNet case, its predicted class, and the final virtual movement. |

Voice decoding processes audio locally using faster-whisper. Its first use loads or downloads the
`small` model. Set `NEUROSAFE_WHISPER_MODEL` to a local model directory to use a prepared model
offline. Local speech recognition is a research input adapter for this branch. The simulator
requires approval of the transcript before parsing it into movement actions. Recorded EEG evidence
and protocol boundaries are documented in [Limb Lab v4](limb_lab_v4_python.md).

The three-dimensional arms are simulated. A physical arm would require its own joint-limit and
workspace policies, actuator adapter, hardware tests, and assessment of voice or EEG input errors.
