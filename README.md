# NeuroSafe SafetyGate

NeuroSafe is a simulation-first research project for a wheeled assistive robot. It explores
whether a spiking action selector and a body model that adapts from motion feedback can help a
robot finish a delivery when traction changes, a corridor is blocked, or sensor updates stop.
An independent SafetyGate checks each proposed movement before the simulator applies it.

## Run the embodied simulator

From the repository root, using Python 3.10 or later:

```bash
python -m pip install -e ".[dashboard]"
python -m streamlit run app/embodied_simulator.py
```

In the simulator, select **Combined challenge**, reset the mission and choose **Run mission**.
You can also step one update at a time. Try blocking the direct route, changing traction, or
disconnecting the pose and range sensors. The map shows the route and travelled path. The
decision panel shows the gate's response, candidate scores, observed and predicted motion,
and a downloadable step log.

## Reproduce the comparison

```bash
neurosafe embodied
neurosafe embodied --scene combined --seed 42 --seed 101 --output artifacts/embodied.json
```

The three controllers share the same planner, simulated sensors and safety policy. Select
**Fixed**, **Adaptive · periodic**, or **Adaptive · spiking** to compare how they choose actions
and respond to changes in wheel response.

The [saved benchmark](reports/embodied_benchmark_v1.2.json) records 150 simulated missions
across five scenarios and ten seeds. Under the combined challenge, median mission times were
20.65 s, 15.80 s and 18.05 s respectively. The spiking selector issued fewer selector updates
than the periodic adaptive controller in this sample, while the periodic adaptive controller
completed the combined run sooner. See the [design and evaluation guide](docs/embodied_control.md)
for the protocol, comparison table, and limits. Controller update counts are software telemetry;
physical performance, CPU cost and energy use require separate measurements.

## Related work in this repository

| Area | Entry point |
| --- | --- |
| Embodied mobile robot | [Simulator](app/embodied_simulator.py) and [design guide](docs/embodied_control.md) |
| Confidence-aware command filtering | [SafetyGate](src/neurosafe/safety_gate.py) and the [original architecture](docs/architecture.md) |
| Prerecorded EEG commands | [Offline EEG protocol](docs/eeg_command_benchmark.md) and [historical results](reports/) |
| Existing mobile-robot replay bridge | [ROS 2 and Gazebo guide](docs/ros2_gazebo.md) |
| Supplementary virtual arms | [Upper-limb research branch](https://github.com/Twadhu/neurosafe-safetygate/tree/research/upper-limb-interfaces) |

The upper-limb branch preserves joint control, text and voice command interfaces, and offline
EEG motor-imagery replay. It provides a place to investigate future arm-specific adapters and
safety policies. The embodied simulator currently runs from virtual robot sensors. Historical
EEG replay and ROS 2 experiments remain independent of its new benchmark.

## Verify

```bash
python -m pip install -e ".[dev,eeg]"
ruff check .
python -m pytest --cov=neurosafe --cov-fail-under=85
```

See the [roadmap](docs/roadmap.md) for hardware integration milestones and [MIT license](LICENSE).
