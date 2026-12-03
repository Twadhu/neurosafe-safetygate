from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from neurosafe.robotics.replay import replay_signal
from neurosafe.robotics.signals import (
    load_physionet_pilot,
    load_signal_csv,
    load_signal_json,
)
from neurosafe.robotics.visualization import build_robot_figure
from neurosafe.safety_gate import SafetyGateConfig

ROOT = Path(__file__).resolve().parents[1]
SIGNAL_DIR = ROOT / "data" / "signals"
PILOT_CSV = ROOT / "reports" / "eeg-command-steering-pilot" / "trials.csv"

st.set_page_config(
    page_title="NeuroSafe Robotics Studio",
    page_icon="🦾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp { background: #080d18; }
      [data-testid="stHeader"] { background: rgba(8,13,24,.82); }
      [data-testid="stSidebar"] { background: #101827; }
      .hero {
        padding: 1.35rem 1.5rem; border: 1px solid #25334a; border-radius: 18px;
        background: linear-gradient(115deg,#121f32 0%,#111827 58%,#182337 100%);
        margin-bottom: 1rem;
      }
      .hero-kicker { color: #34d9c3; font-size: .75rem; letter-spacing: .18em; font-weight: 700; }
      .hero-title { color: #f1f5f9; font-size: 2rem; font-weight: 800; margin: .35rem 0; }
      .hero-copy { color: #a9b8cc; margin: 0; }
      div[data-testid="stMetric"] {
        background: #111c2d; border: 1px solid #25334a; padding: 12px 14px; border-radius: 13px;
      }
      .source-note {
        background: #111c2d; border-left: 3px solid #34d9c3; padding: .75rem 1rem;
        border-radius: 8px; color: #cbd5e1; margin: .5rem 0 1rem 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">NEUROSAFE · SIMULATION LAB · 3D UPPER LIMB DIGITAL TWIN</div>
      <div class="hero-title">Robotics Studio</div>
      <p class="hero-copy">Select a recorded command sequence, replay it, and inspect how the
      bilateral robot arms and articulated hands respond through the SafetyGate.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## Signal source")
    source_mode = st.radio(
        "Choose the signal library",
        ["Built-in demonstrations", "Recorded PhysioNet pilot", "Upload my signal"],
        help="You can replay included sequences, offline EEG-derived predictions, or your own JSON/CSV events.",
    )

    sequence = None
    if source_mode == "Built-in demonstrations":
        signal_files = sorted(SIGNAL_DIR.glob("*.json"))
        if not signal_files:
            st.error("No demonstration signals were found in data/signals.")
            st.stop()
        selected_file = st.selectbox(
            "Select a movement sequence",
            signal_files,
            format_func=lambda path: path.stem.replace("_", " ").title(),
        )
        try:
            sequence = load_signal_json(selected_file)
        except (OSError, ValueError, TypeError) as error:
            st.error(f"Could not load this signal: {error}")
            st.stop()

    elif source_mode == "Recorded PhysioNet pilot":
        if not PILOT_CSV.exists():
            st.error("The committed PhysioNet pilot prediction file is missing.")
            st.stop()
        participant = st.selectbox("Participant", list(range(1, 11)), index=0)
        policy_labels = {
            "three_class_abstention": "Safety-gated replay (recommended)",
            "three_class_argmax": "Raw three-class prediction",
            "forced_binary_motion": "Forced movement baseline",
            "always_hold": "Always hold baseline",
        }
        policy = st.selectbox(
            "Recorded prediction policy",
            list(policy_labels),
            format_func=lambda value: policy_labels[value],
        )
        try:
            sequence = load_physionet_pilot(PILOT_CSV, participant, policy)
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Could not load the recorded pilot: {error}")
            st.stop()

    else:
        uploaded = st.file_uploader("Upload a signal sequence", type=["json", "csv"])
        if uploaded is None:
            st.info("Upload a JSON or CSV file with timestamp and intent columns.")
            st.stop()
        try:
            if uploaded.name.lower().endswith(".json"):
                sequence = load_signal_json(uploaded.getvalue())
            else:
                sequence = load_signal_csv(
                    uploaded.getvalue(),
                    signal_id=Path(uploaded.name).stem,
                    name=uploaded.name,
                )
        except (UnicodeDecodeError, ValueError, TypeError, OSError) as error:
            st.error(f"Signal file could not be imported: {error}")
            st.stop()

    st.divider()
    st.markdown("## Replay configuration")
    fps = st.slider("Animation smoothness (FPS)", 6, 24, 12, 2)
    playback_speed = st.slider("Playback speed", 0.5, 2.0, 1.0, 0.1)
    execute_threshold = st.slider("Execute confidence", 0.60, 0.99, 0.80, 0.01)
    restrict_threshold = st.slider(
        "Restrict confidence",
        0.20,
        float(execute_threshold),
        min(0.60, float(execute_threshold)),
        0.01,
    )
    obstacle_limit = st.slider("Minimum obstacle clearance (m)", 0.10, 1.00, 0.35, 0.05)
    st.caption("All movements are simulated. No physical actuator is connected.")

if sequence is None:
    st.stop()

gate_config = SafetyGateConfig(
    execute_threshold=float(execute_threshold),
    restrict_threshold=float(restrict_threshold),
    maximum_entropy=0.98,
    minimum_obstacle_distance_m=float(obstacle_limit),
)
try:
    replay = replay_signal(sequence, fps=fps, gate_config=gate_config)
except (ValueError, RuntimeError) as error:
    st.error(f"Replay could not be generated: {error}")
    st.stop()

if sequence.source_type == "recorded_eeg_predictions":
    st.markdown(
        """
        <div class="source-note"><b>Recorded EEG-derived replay.</b> These are offline model
        predictions from the PhysioNet 10-participant pilot, not raw EEG waveforms and not a
        live BCI stream. The selected participant's recorded command outputs are replayed
        through the virtual robot and the simulator's SafetyGate.</div>
        """,
        unsafe_allow_html=True,
    )
elif sequence.source_type == "synthetic_demo":
    st.markdown(
        """
        <div class="source-note"><b>Demonstration signal.</b> This is a deterministic command
        sequence created to exercise the simulator. It is not a measured EEG recording.</div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <div class="source-note"><b>User-imported signal.</b> The uploaded events are interpreted
        as requested robot intents and checked by the SafetyGate before motion is simulated.</div>
        """,
        unsafe_allow_html=True,
    )

metric_cols = st.columns(5)
metric_cols[0].metric("Signal events", len(sequence.events))
metric_cols[1].metric("Executed motions", replay.executed_count)
metric_cols[2].metric("Restricted", replay.restricted_count)
metric_cols[3].metric("Safe stops", replay.safe_stop_count)
metric_cols[4].metric("Replay duration", f"{replay.duration_s:.1f} s")

st.markdown(f"### {sequence.name}")
st.caption(sequence.description)

simulation_tab, events_tab, telemetry_tab, guide_tab = st.tabs(
    ["3D robot simulation", "Signal event log", "Joint telemetry", "Simulator guide"]
)

with simulation_tab:
    st.markdown("#### Bilateral articulated robot arms")
    st.caption(
        "Use the Play/Pause controls and timeline inside the 3D viewer. "
        "Rotate the scene with the mouse and zoom with the scroll wheel."
    )
    figure = build_robot_figure(replay, playback_speed=playback_speed)
    st.plotly_chart(
        figure,
        use_container_width=True,
        config={"displaylogo": False, "scrollZoom": True},
        key="robotics_3d_replay",
    )

with events_tab:
    st.markdown("#### Recorded signal and SafetyGate decisions")
    event_data = pd.DataFrame(replay.event_rows())
    if not event_data.empty:
        event_data["timestamp_s"] = event_data["timestamp_s"].round(3)
        event_data["confidence"] = (event_data["confidence"] * 100).round(1)
        event_data = event_data.rename(
            columns={
                "event_index": "Event",
                "timestamp_s": "Time (s)",
                "intent": "Requested intent",
                "true_label": "Recorded label",
                "confidence": "Confidence (%)",
                "decision": "Safety decision",
                "output_command": "Gate output",
                "speed_scale": "Speed scale",
                "executed": "Motion executed",
                "reason": "Safety reason",
                "note": "Signal note",
            }
        )
        st.dataframe(event_data, use_container_width=True, hide_index=True)
        st.download_button(
            "Download event audit CSV",
            event_data.to_csv(index=False).encode("utf-8"),
            file_name=f"{sequence.signal_id}_event_audit.csv",
            mime="text/csv",
        )

with telemetry_tab:
    st.markdown("#### Joint angles and finger articulation")
    telemetry = pd.DataFrame(replay.frame_rows())
    if not telemetry.empty:
        telemetry = telemetry.set_index("time_s")
        left, right = st.columns(2)
        with left:
            st.markdown("**Left arm**")
            st.line_chart(
                telemetry[
                    [
                        "left_shoulder_pitch_deg",
                        "left_elbow_flex_deg",
                        "left_wrist_roll_deg",
                    ]
                ]
            )
            st.line_chart(telemetry[["left_finger_curl_mean"]])
        with right:
            st.markdown("**Right arm**")
            st.line_chart(
                telemetry[
                    [
                        "right_shoulder_pitch_deg",
                        "right_elbow_flex_deg",
                        "right_wrist_roll_deg",
                    ]
                ]
            )
            st.line_chart(telemetry[["right_finger_curl_mean"]])
        st.download_button(
            "Download joint telemetry CSV",
            telemetry.reset_index().to_csv(index=False).encode("utf-8"),
            file_name=f"{sequence.signal_id}_joint_telemetry.csv",
            mime="text/csv",
        )

with guide_tab:
    st.markdown(
        """
        #### What the simulator can demonstrate

        - **Arm articulation:** shoulder pitch, yaw and roll, elbow flexion, forearm rotation,
          and wrist pitch/yaw.
        - **Hand articulation:** five digit channels, thumb opposition, whole-hand grasp,
          release, pinch, and individual finger-flex commands.
        - **Bilateral control:** independent left and right arm targets or coordinated movement.
        - **Safety layer:** confidence thresholds, restricted-speed motion, obstacle overrides,
          explicit emergency stop, and safe hold.
        - **Recorded replay:** built-in command sequences, the committed offline PhysioNet pilot,
          and user-imported JSON or CSV events.

        #### Scientific boundary

        The PhysioNet pilot contains offline model predictions from cue-aligned EEG windows.
        It is not a continuous live decoder. The individual finger gestures in the demonstration
        library are simulator commands, not independently decoded EEG classes. This project is
        a research and visualization prototype, not a medical device or validated prosthesis.
        """
    )
    st.markdown("#### Supported signal intents")
    st.code(
        "HOLD / REST / SAFE_STOP / RETURN_NEUTRAL\n"
        "LEFT_ARM_REACH / RIGHT_ARM_REACH / BILATERAL_REACH\n"
        "OPEN_LEFT_HAND / CLOSE_LEFT_HAND / LEFT_PINCH\n"
        "OPEN_RIGHT_HAND / CLOSE_RIGHT_HAND / RIGHT_PINCH\n"
        "LEFT_INDEX_FLEX / LEFT_MIDDLE_FLEX / LEFT_RING_FLEX / LEFT_PINKY_FLEX\n"
        "RIGHT_INDEX_FLEX / RIGHT_MIDDLE_FLEX / RIGHT_RING_FLEX / RIGHT_PINKY_FLEX\n"
        "LEFT_THUMB_OPPOSE / RIGHT_THUMB_OPPOSE\n"
        "LEFT_ELBOW_FLEX / RIGHT_ELBOW_FLEX\n"
        "LEFT_WRIST_ROTATE / RIGHT_WRIST_ROTATE",
        language="text",
    )

st.divider()
st.caption(
    "NEUROSAFE ROBOTICS STUDIO · Software-only digital twin · "
    "Offline replay · No hardware connection"
)
