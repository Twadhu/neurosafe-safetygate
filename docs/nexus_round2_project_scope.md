# NEXUS 2026 scope freeze: NeuroSafe SafetyGate

## Why this scope is frozen

The team's NEXUS registration describes a confidence-aware safety system for an **assistive mobile robot**. The competition rules state that major post-Round-1 changes require organizer approval. Therefore the Round 2 submission retains the mobile-robot problem, research question and demonstrator as the primary project.

## Primary project

**NeuroSafe SafetyGate: Confidence-Aware EEG Command Filtering for Assistive Mobile Robots**

The project investigates how a safety middleware layer can filter uncertain EEG-derived steering commands before they reach an assistive mobile robot.

### Core problem
A motor-imagery classifier can output an incorrect or uncertain LEFT/RIGHT command. A direct mapping from the highest-scoring class to robot motion does not account for uncertainty, stale messages, sensor context or emergency-stop state.

### Core solution
A Python SafetyGate evaluates classifier scores and robot context and returns:
- EXECUTE: pass the command.
- RESTRICT: pass the command at a reduced simulated speed.
- SAFE_STOP: reject the command and hold/stop.

### Primary prototype
- Python SafetyGate and metrics.
- Public PhysioNet motor-imagery evaluation.
- Deterministic differential-drive robot simulator.
- Streamlit dashboard and trial audit.
- ROS 2/Gazebo software replay path.

## Supplementary software prototypes

The repository also contains:
1. A manually operated assistive communication board in English, Arabic and Vietnamese.
2. A 3D upper-limb Robotics Studio with Limb Lab v4 replay.

These are retained as optional accessibility and simulation explorations. They do not replace the registered mobile-robot research question, are not connected to a physical robot, and do not establish patient usability or clinical benefit. If the team wishes to change the official contest scope to prosthetic-hand control, it must first obtain written approval from the organizer.

## Claims that are allowed

- The SafetyGate software implements confidence and hard-context decision rules.
- The team has evaluated public EEG data offline using participant-disjoint splits.
- The 900-window pilot demonstrates a measured trade-off between false movement during rest and retained movement output.
- The repository contains robot simulation and ROS 2/Gazebo integration code.
- The supplementary communication and upper-limb prototypes are software demonstrations.

## Claims that are not allowed without new evidence

- The system is clinically safe or certified.
- The system has been validated with patients or caregivers.
- The system works with a live EEG headset in real time.
- A physical mobile robot has passed integrated safety tests.
- The model reliably decodes intent across the general population.
- The upper-limb simulator is a physical prosthesis or independently decoded finger controller.
