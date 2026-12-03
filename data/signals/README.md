# Signal library

The JSON files in this directory are deterministic demonstration command sequences. They are
not raw EEG recordings and must not be described as measured neural signals.

Each sequence contains:
- signal_id, name, description, source_type, and sampling_rate_hz
- an ordered events array
- timestamp_s, intent, confidence, and duration_s for each event
- optional true_label, note, and obstacle_distance_m fields

Supported intents include bilateral reach, elbow and wrist movement, whole-hand open/close,
pinch, thumb opposition, and individual finger flexion. Individual-finger actions demonstrate
the simulator's joint model. They are not claims of independent finger decoding from EEG.

For real offline EEG-derived replay, the application can load the committed PhysioNet pilot
predictions from reports/eeg-command-steering-pilot/trials.csv. This file contains prediction
outputs, not raw EEG waveforms.
