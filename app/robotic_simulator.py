from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import streamlit as st

from neurosafe.robotics.kinematics import ArmPose, neutral_pose
from neurosafe.robotics.limb_lab_eeg import (
    decide,
    load_limb_lab_eeg,
    make_eeg_sequence,
    recompute_recorded_window,
    summarize,
)
from neurosafe.robotics.replay import replay_signal
from neurosafe.robotics.signals import (
    SignalEvent,
    SignalSequence,
    load_physionet_pilot,
    load_signal_csv,
    load_signal_json,
)
from neurosafe.robotics.text_commands import parse_text_sequence
from neurosafe.robotics.visualization import build_robot_figure
from neurosafe.safety_gate import SafetyGateConfig

ROOT = Path(__file__).resolve().parents[1]
SIGNAL_DIR = ROOT / "data" / "signals"
PILOT_CSV = ROOT / "reports" / "eeg-command-steering-pilot" / "trials.csv"
LIMB_LAB_EEG = ROOT / "data" / "limb_lab" / "physionet_s008_v4.json.gz"


@st.cache_data(show_spinner=False)
def limb_lab_eeg(path: Path, file_version: int):
    return load_limb_lab_eeg(path)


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
        [
            "Built-in demonstrations", "Recorded PhysioNet pilot", "Upload my signal",
            "Limb Lab v4: Text commands", "Limb Lab: Voice commands",
            "Limb Lab v4: Joint positions",
            "Limb Lab v4: Five-class EEG replay",
        ],
        help="You can replay included sequences, offline EEG-derived predictions, or your own JSON/CSV events.",
    )

    sequence = None
    initial_pose = None
    expanded_eeg = None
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

    elif source_mode == "Limb Lab v4: Text commands":
        st.caption("Arabic, English, or Vietnamese. Separate steps with «ثم», “then”, or “rồi”.")
        text = st.text_area(
            "Movement commands",
            value="ارفع الذراع اليمنى ببطء ثم اقبض اليد اليمنى ثم افتح القبضة",
            max_chars=400,
        )
        try:
            sequence = parse_text_sequence(text)
        except ValueError as error:
            st.error(str(error))
            st.stop()

    elif source_mode == "Limb Lab: Voice commands":
        from neurosafe.robotics.speech import transcribe

        st.caption("Research simulator. Review the locally transcribed command before replay.")
        languages = {"English": "en", "Arabic": "ar", "Vietnamese": "vi"}
        language = st.selectbox("Recording language", tuple(languages))
        clip = st.audio_input("Voice command")
        if st.button("Transcribe recording", disabled=clip is None):
            st.session_state.pop("approved_voice_command", None)
            try:
                transcript = transcribe(clip.getvalue(), languages[language])
            except (RuntimeError, ValueError) as error:
                st.error(str(error))
            else:
                st.session_state["voice_transcript"] = transcript
        with st.form("voice_review"):
            confirmed = st.text_area("Review command", key="voice_transcript", max_chars=400)
            replay_confirmed = st.form_submit_button("Replay approved command")
        if replay_confirmed:
            st.session_state["approved_voice_command"] = confirmed
        approved = st.session_state.get("approved_voice_command")
        if not approved:
            st.info("Record a command or enter it in the review box, then approve replay.")
            st.stop()
        try:
            sequence = parse_text_sequence(approved)
        except ValueError as error:
            st.error(str(error))
            st.stop()

    elif source_mode == "Limb Lab v4: Joint positions":
        side = st.radio("Select arm", ["Left", "Right", "Both"])
        pitch = st.slider("Shoulder forward pitch (°)", -35, 115, 8)
        roll = st.slider("Shoulder lateral roll (°)", -70, 35, 0)
        elbow = st.slider("Elbow flexion (°)", 8, 120, 58)
        wrist = st.slider("Wrist rotation (°)", -80, 95, 0)
        curl = st.slider("Finger curl", 0.0, 1.0, 0.04, 0.01)
        arm = ArmPose(
            shoulder_pitch_deg=pitch, shoulder_roll_deg=roll, elbow_flex_deg=elbow,
            forearm_roll_deg=wrist, finger_curl=(curl, curl, curl, curl, curl),
        )
        sides = ["left", "right"] if side == "Both" else [side.lower()]
        initial_pose = replace(neutral_pose(), **dict.fromkeys(sides, arm))
        sequence = SignalSequence(
            "manual-pose", "Manual joint positions", "Static pose in the existing 3D model.",
            "manual_pose", (SignalEvent(0, "HOLD"),),
        )

    elif source_mode == "Limb Lab v4: Five-class EEG replay":
        try:
            model = limb_lab_eeg(LIMB_LAB_EEG, LIMB_LAB_EEG.stat().st_mtime_ns)
            case_index = st.selectbox(
                "Recorded EEG window",
                range(len(model.windows)),
                format_func=lambda index: (
                    f"R{model.windows[index].run:02d}/{model.windows[index].sample} · "
                    f"{model.windows[index].cue}"
                ),
            )
            window = model.windows[case_index]
            recompute = st.checkbox(
                "Recompute scores from the saved 64-channel EEG window",
                disabled=window.raw_uv_i16le is None,
            )
            threshold = st.slider("EEG minimum score", 0.0, 1.0, model.rest_threshold, 0.005)
            margin = st.slider("EEG minimum score separation", 0.0, 1.0, model.margin, 0.005)
            scores = recompute_recorded_window(model, window) if recompute else window.scores
            decision = decide(model, scores, threshold, margin)
            sequence = make_eeg_sequence(model, window, decision)
            expanded_eeg = (model, window, scores, decision, threshold, margin, recompute)
        except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
            st.error(f"Could not evaluate the recorded window: {error}")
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
    replay = replay_signal(sequence, fps=fps, gate_config=gate_config, initial_pose=initial_pose)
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
elif expanded_eeg is not None:
    model, window, scores, decision, threshold, margin, recompute = expanded_eeg
    st.info(
        "Limb Lab v4 · offline five-class research on S008. The 3D rig models arms and hands. "
        "Foot imagery remains a classification result and is rendered as hold."
    )
    columns = st.columns(4)
    columns[0].metric("Recorded cue", window.cue)
    columns[1].metric("Classifier output", decision.prediction)
    columns[2].metric("EEG decision", decision.output)
    columns[3].metric("Final 3D decision", replay.events[0].decision)
    st.caption(
        f"Score {decision.confidence:.1%} · separation {decision.separation:.1%} · "
        f"{decision.reason} · " + ("Python recomputation" if recompute else "saved model scores")
    )
    st.caption(f"Requested pose: {replay.events[0].intent} · SafetyGate: {replay.events[0].reason}")
    with st.expander("Scores, traces, and held-out results"):
        st.bar_chart(pd.Series(scores, index=model.classes), y_label="Class score")
        traces = pd.DataFrame(dict(zip(model.trace_channels, window.traces_uv, strict=True)))
        traces.index = traces.index / 40.0
        st.line_chart(traces, x_label="Seconds", y_label="µV")
        result = summarize(model, threshold, margin)
        st.write(
            f"Archived top-class accuracy: {result['top_class_correct']} / {result['windows']}. "
            f"False movement decisions during rest: {result['rest_false_motion']} / "
            f"{result['rest_windows']}. Correct movement decisions: {result['movement_correct']} / "
            f"{result['movement_windows']}."
        )
        st.caption(
            "These figures evaluate the EEG threshold and separation rules. The 3D simulation "
            "also applies the existing SafetyGate. Results represent an offline held-out run "
            "comparison for one previously calibrated participant."
        )

elif sequence.source_type in {"manual_text", "manual_pose"}:
    st.info("Operator-generated virtual motion. Use the 3D player to replay the result.")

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
