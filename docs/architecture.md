# System architecture

The simulator pipeline is:

1. A built-in, recorded, or user-imported signal is selected.
2. Signal ingestion validates intent names, timestamps, confidence values, and event order.
3. The replay engine converts each event into a command prediction and safety context.
4. SafetyGate checks confidence, uncertainty, obstacles, stale data, communication, and
   emergency-stop conditions before a requested movement is permitted.
5. The joint controller maps permitted intents to bounded shoulder, elbow, wrist, palm,
   thumb, and finger targets.
6. The trajectory interpolator produces deterministic intermediate poses.
7. Forward kinematics calculates the 3D geometry for both arms and hands.
8. The visualization layer renders the motion and provides a replay timeline.
9. Event decisions and joint telemetry can be inspected and exported.

## Robotics Studio

The primary interactive workspace is app/robotic_simulator.py. It is a software-only digital
twin for two articulated upper limbs. Users can choose a built-in demonstration, replay one
participant from the committed offline PhysioNet pilot, or import a JSON/CSV event sequence.

## Safety decision policy

| Decision | Condition | Simulated behaviour |
|---|---|---|
| EXECUTE | Confidence passes the execute threshold and hard checks pass | Normal target trajectory |
| RESTRICT | Confidence is between the restrict and execute thresholds | Slower target trajectory |
| SAFE_STOP | Low confidence, high uncertainty, obstacle override, invalid or stale input, or emergency stop | Hold the last safe pose |

The SafetyGate is a research software layer, not a certified safety controller.

## Kinematic model

Each arm has shoulder pitch, yaw, and roll, elbow flexion, forearm roll, and wrist pitch/yaw.
The hand contains four finger-flexion channels and a thumb channel with opposition. The
simulator supports bilateral reach, elbow and wrist gestures, open/close, pinch, thumb
opposition, and individual finger-flex demonstrations.

The kinematic model is deterministic and bounded for repeatable tests. It is a visual
skeleton model, not a validated biomechanical model or a physical robot.

## Signal provenance

- Built-in sequences are deterministic examples authored to exercise the simulator.
- The PhysioNet adapter replays offline prediction rows from the existing pilot report.
  Those rows are not raw EEG waveform data and are not a live BCI stream.
- User-imported JSON/CSV files represent timestamped intents. Their provenance must be
  documented by the person importing them.

Individual finger actions in the demonstration library are simulator commands. The current
EEG experiments do not establish independent finger decoding. MILimbEEG supports rest,
left-hand closing, and right-hand closing imagery for the existing hand-level benchmark.

## Research and hardware boundary

No physical actuator, microcontroller, EEG headset, or hardware interface is connected by
Robotics Studio. The older ROS 2 and Gazebo differential-drive work remains preserved as
separate software validation. A later physical prototype requires independent hardware
safety, mechanical and electrical limits, risk analysis, supervised testing, and appropriate
institutional approval.
