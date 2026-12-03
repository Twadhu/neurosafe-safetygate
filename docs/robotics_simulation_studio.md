# NeuroSafe Robotics Studio

## Purpose

Robotics Studio is the software-only upper-limb simulation workspace. A user selects a
prerecorded command sequence, replays it, and watches the left and right articulated arms
and hands move in a 3D scene. The replay engine routes every movement request through the
existing NeuroSafe SafetyGate before changing the simulated joint targets.

No physical robot, microcontroller, EEG headset, or actuator is connected by this application.

## Launch

Install the dashboard dependencies and development tools:

PowerShell:

    .\.venv\Scripts\python.exe -m pip install -e ".[dev,dashboard]"

Then launch:

    .\.venv\Scripts\streamlit.exe run app\robotic_simulator.py

Or run the convenience script:

    .\scripts\run_robotics_studio.ps1

Linux and macOS:

    python -m pip install -e ".[dev,dashboard]"
    streamlit run app/robotic_simulator.py

## Signal sources

### Built-in demonstration library

The data/signals directory contains deterministic sequences for:
- bilateral reaching, wrist rotation, pinch, grasp, release, and neutral return
- individual finger flexion and thumb opposition
- confidence, obstacle, restricted-speed, and emergency-stop scenarios

These are simulator command examples, not measured EEG.

### Recorded PhysioNet pilot

The app can replay one participant at a time from
reports/eeg-command-steering-pilot/trials.csv. Select participant 1 through 10 and one
of the stored policies. The file contains 900 offline prediction records across 10
participants. The application maps HOLD to a stationary hand, LEFT to left-hand closing,
and RIGHT to right-hand closing.

This is a replay of offline EEG-derived predictions. It is not a raw EEG waveform viewer,
a live decoder, or evidence of reliable real-time intent recognition. The original pilot
has known limitations described in docs/eeg_command_benchmark.md.

### User-imported signals

JSON format:

    {
      "signal_id": "my-sequence",
      "name": "My arm movement",
      "description": "Imported motion sequence",
      "source_type": "user_imported",
      "sampling_rate_hz": 10,
      "events": [
        {
          "timestamp_s": 0.0,
          "intent": "LEFT_ARM_REACH",
          "confidence": 0.95,
          "duration_s": 0.8
        },
        {
          "timestamp_s": 1.0,
          "intent": "LEFT_PINCH",
          "confidence": 0.91,
          "duration_s": 0.5
        }
      ]
    }

CSV format requires a header with timestamp_s and intent. Optional columns are confidence,
duration_s, true_label, and note. Aliases LEFT, RIGHT, LEFT_FIST, RIGHT_FIST, and HOLD are
normalized to hand-level intents.

## Supported intent vocabulary

- HOLD, REST, SAFE_STOP, RETURN_NEUTRAL
- OPEN_LEFT_HAND, CLOSE_LEFT_HAND, OPEN_RIGHT_HAND, CLOSE_RIGHT_HAND
- OPEN_BOTH_HANDS, CLOSE_BOTH_HANDS
- LEFT_PINCH, RIGHT_PINCH
- LEFT_INDEX_FLEX, LEFT_MIDDLE_FLEX, LEFT_RING_FLEX, LEFT_PINKY_FLEX
- RIGHT_INDEX_FLEX, RIGHT_MIDDLE_FLEX, RIGHT_RING_FLEX, RIGHT_PINKY_FLEX
- LEFT_THUMB_OPPOSE, RIGHT_THUMB_OPPOSE
- LEFT_ARM_REACH, RIGHT_ARM_REACH, BILATERAL_REACH
- LEFT_ELBOW_FLEX, RIGHT_ELBOW_FLEX
- LEFT_WRIST_ROTATE, RIGHT_WRIST_ROTATE

The five digit channels in the virtual hand are joint controls. Individual-finger actions
can be demonstrated in the simulator, but the currently evaluated EEG datasets do not
establish independent finger decoding. The existing MILimbEEG benchmark supports rest,
left-hand closing, and right-hand closing imagery. Do not relabel a simulator gesture as
an EEG class without a separate dataset and validation.

## Simulation pipeline

1. Load and validate a JSON or CSV signal sequence.
2. Convert each recorded output into a timestamped intent event.
3. Create a prediction and robot context for each event.
4. Run the prediction through SafetyGate.
5. Execute permitted targets, slow restricted targets, and hold the last safe pose on
   SAFE_STOP or an obstacle override.
6. Interpolate joint targets and calculate arm, wrist, palm, thumb, and finger geometry.
7. Render the bilateral skeleton in Plotly 3D and expose an event audit and joint telemetry.

The arm model includes shoulder pitch/yaw/roll, elbow flexion, forearm roll, and wrist
pitch/yaw. Each hand has four finger flexion channels plus a thumb channel and opposition.
The kinematics are deterministic and bounded for repeatable software tests.

## Safety and research boundary

The SafetyGate is an educational software control layer, not a certified safety controller.
The 3D rig is a kinematic visualization, not a validated biomechanical or hardware model.
The pilot data is cue-aligned and offline. The interface does not claim clinical utility,
closed-loop EEG performance, or real-world robot safety.

Before any later hardware work, the project would need an independent hardware emergency
stop, mechanical and electrical limits, formal risk analysis, supervised testing, and
appropriate institutional approval.
