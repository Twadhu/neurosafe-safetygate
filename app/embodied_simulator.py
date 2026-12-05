"""Interactive NeuroSafe delivery simulator and experiment dashboard."""

from math import cos, sin

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from neurosafe.embodied.controller import MODES, SAFE_MARGIN
from neurosafe.embodied.experiment import Mission, benchmark
from neurosafe.embodied.world import (
    DESTINATION,
    RADIUS,
    SCENES,
    START,
    SURFACE_END,
    SURFACE_START,
)

MODE_LABELS = dict(zip(MODES, ("Fixed", "Adaptive · periodic", "Adaptive · spiking")))
SCENE_LABELS = dict(
    zip(
        SCENES,
        (
            "Standard delivery",
            "Low-traction section",
            "Blocked corridor",
            "Sensor outage",
            "Combined challenge",
        ),
    )
)


def arena(mission: Mission, surface_enabled: bool) -> go.Figure:
    fig = go.Figure()
    if surface_enabled or mission.scenario.surface:
        fig.add_vrect(
            x0=SURFACE_START,
            x1=SURFACE_END,
            fillcolor="#ffb75d",
            opacity=0.12,
            line_width=0,
            layer="below",
            annotation_text="Low-traction section",
        )
    for obstacle in mission.obstacles:
        extent = obstacle.radius + RADIUS + SAFE_MARGIN
        fig.add_shape(
            type="circle",
            x0=obstacle.x - extent,
            x1=obstacle.x + extent,
            y0=obstacle.y - extent,
            y1=obstacle.y + extent,
            line={"color": "#ffae7c", "dash": "dot"},
            fillcolor="rgba(251,146,60,0.10)",
        )
        fig.add_shape(
            type="circle",
            x0=obstacle.x - obstacle.radius,
            x1=obstacle.x + obstacle.radius,
            y0=obstacle.y - obstacle.radius,
            y1=obstacle.y + obstacle.radius,
            line={"color": "#ffae7c"},
            fillcolor="#c95f47",
        )
    pose = mission.world.pose
    route = mission.controller.route
    if route:
        fig.add_scatter(
            x=[pose.x, *(point[0] for point in route)],
            y=[pose.y, *(point[1] for point in route)],
            mode="lines+markers",
            name="Planned route",
            line={"color": "#829bb8", "dash": "dash"},
        )
    fig.add_scatter(
        x=[START[0], *(row.x for row in mission.history)],
        y=[START[1], *(row.y for row in mission.history)],
        mode="lines",
        name="Travelled",
        line={"color": "#38dec0", "width": 3},
    )
    gx, gy = mission.goal
    fig.add_scatter(
        x=[START[0], gx],
        y=[START[1], gy],
        mode="markers+text",
        marker={"color": ["#62a7ff", "#f5cb75"], "size": 10, "symbol": "diamond"},
        text=["Pickup", "Delivery"],
        textposition="top center",
        name="Stations",
    )
    fig.add_shape(
        type="circle",
        x0=pose.x - RADIUS,
        x1=pose.x + RADIUS,
        y0=pose.y - RADIUS,
        y1=pose.y + RADIUS,
        fillcolor="#38dec0",
        line={"color": "#baffec"},
    )
    fig.add_shape(
        type="line",
        x0=pose.x,
        y0=pose.y,
        x1=pose.x + cos(pose.heading) * 0.24,
        y1=pose.y + sin(pose.heading) * 0.24,
        line={"color": "#e8fff9", "width": 3},
    )
    fig.update_layout(
        template="plotly_dark",
        font={"color": "#d6e4f1"},
        height=405,
        margin={"l": 36, "r": 15, "t": 20, "b": 60},
        paper_bgcolor="#101b26",
        plot_bgcolor="#101b26",
        legend={"orientation": "h", "y": -0.23},
        uirevision="arena",
    )
    fig.update_xaxes(title="Position east (m)", range=[-0.45, 5.35], gridcolor="#243649")
    fig.update_yaxes(
        title="Position north (m)",
        range=[-1.7, 1.7],
        gridcolor="#243649",
        scaleanchor="x",
        scaleratio=1,
    )
    return fig


st.set_page_config(page_title="NeuroSafe | Embodied simulator", layout="wide")
st.title("NeuroSafe SafetyGate")
st.caption("Embodied motor simulation · step through a delivery or watch it respond in real time")

with st.sidebar:
    st.header("Mission controls")
    with st.form("settings"):
        scene = st.selectbox("Scenario", tuple(SCENES), format_func=SCENE_LABELS.get)
        mode = st.selectbox("Controller", MODES, index=2, format_func=MODE_LABELS.get)
        seed = st.number_input("Simulation seed", min_value=0, max_value=99999, value=42)
        destination = st.selectbox("Delivery station", ("Centre", "Upper", "Lower"))
        reset = st.form_submit_button("Reset mission", use_container_width=True)
    block = st.toggle("Block the direct route")
    slip = st.toggle("Change traction in the marked section")
    cut = st.toggle("Disconnect pose / range sensors")
    estop = st.toggle("Emergency stop")
    st.caption("The stop switch remains available during a sensor disconnect.")

if reset or "mission" not in st.session_state:
    goal = (DESTINATION[0], {"Centre": 0.0, "Upper": 0.78, "Lower": -0.78}[destination])
    st.session_state.mission = Mission(scene, mode, int(seed), goal)
    st.session_state.running = False
mission = st.session_state.mission


def toggle_run() -> None:
    st.session_state.running = not st.session_state.running


run_col, step_col, advance_col = st.columns(3)
run_col.button(
    "Pause" if st.session_state.running else "Run mission",
    key="run_pause",
    on_click=toggle_run,
    disabled=mission.finished,
    type="primary",
    use_container_width=True,
)
step_once = step_col.button(
    "Single step", disabled=mission.finished or st.session_state.running, use_container_width=True
)
advance = advance_col.button(
    "Advance 1 second",
    disabled=mission.finished or st.session_state.running,
    use_container_width=True,
)
if step_once or advance:
    for _ in range(10 if advance else 1):
        mission.step(block_route=block, sensor_cut=cut, slippery=slip, emergency_stop=estop)


@st.fragment(run_every=0.45 if st.session_state.running else None)
def live_panel() -> None:
    if st.session_state.running:
        for _ in range(4):
            mission.step(block_route=block, sensor_cut=cut, slippery=slip, emergency_stop=estop)
        if mission.finished:
            st.session_state.running = False
            st.rerun()
    stats = mission.summary()
    decision = mission.action
    if mission.reached_goal:
        status = "Delivered"
    elif mission.finished:
        status = "Ended"
    else:
        status = "Running" if st.session_state.running else "Paused"
    st.subheader(f"{SCENE_LABELS[mission.scene_name]} · {MODE_LABELS[mission.controller.mode]}")
    metrics = st.columns(4)
    metrics[0].metric("Mission", status if mission.history else "Ready")
    metrics[1].metric("Elapsed", f"{stats['time_s']:.1f} s")
    metrics[2].metric("Goal distance", f"{stats['goal_error_m']:.2f} m")
    metrics[3].metric("Contacts", stats["collisions"])
    map_col, control_col = st.columns([2, 1])
    map_col.plotly_chart(arena(mission, slip), use_container_width=True, theme=None)
    with control_col:
        st.subheader("SafetyGate decision")
        st.markdown(f"**{decision.decision.value}** · {decision.skill.replace('_', ' ')}")
        st.write(decision.reason)
        if mission.history:
            latest = mission.history[-1]
            age = "missing" if latest.sensor_age_s is None else f"{latest.sensor_age_s:.2f} s"
            st.caption(f"Sensor age {age} · Floor zone {latest.floor_zone}")
        if decision.scores:
            with st.expander("Candidate scores"):
                for skill, value in sorted(decision.scores.items(), key=lambda item: -item[1]):
                    st.progress(value, text=skill.replace("_", " "))
        st.caption(
            f"Learned gains · forward {mission.controller.model.forward:.2f} · "
            f"turn {mission.controller.model.turn:.2f}"
        )
        updates = stats["neural_updates"] + stats["periodic_selections"]
        st.caption(f"Selector updates {updates} · spikes {stats['spikes']}")
        st.download_button(
            "Download step log",
            mission.csv(),
            "neurosafe_delivery.csv",
            "text/csv",
            disabled=not mission.history,
        )
    if mission.history:
        with st.expander("Body adaptation over time"):
            columns = [
                "time_s",
                "predicted_forward_gain",
                "predicted_turn_gain",
                "predicted_forward_mps",
                "measured_forward_mps",
                "predicted_turn_rad_s",
                "measured_turn_rad_s",
            ]
            records = pd.DataFrame(
                {column: [getattr(row, column) for row in mission.history] for column in columns}
            ).set_index("time_s")
            st.line_chart(records[["predicted_forward_gain", "predicted_turn_gain"]])
            st.line_chart(records[["predicted_forward_mps", "measured_forward_mps"]])
            st.line_chart(records[["predicted_turn_rad_s", "measured_turn_rad_s"]])


live_panel()
with st.expander("Compare controllers on the combined scenario"):
    st.write("Each controller gets the same scenario, sensor seed and SafetyGate.")
    if st.button("Run paired benchmark"):
        st.session_state.comparison = benchmark(("combined",), (int(seed),))["runs"]
    if "comparison" in st.session_state:
        st.dataframe(
            [
                {
                    "Seed": row["seed"],
                    "Controller": MODE_LABELS[row["mode"]],
                    "Delivered": row["reached_goal"],
                    "Time (s)": row["time_s"],
                    "Min clearance (m)": row["minimum_clearance_m"],
                    "Contacts": row["collisions"],
                    "Steps inside margin": row["samples_inside_margin"],
                    "Selector updates": row["periodic_selections"] + row["neural_updates"],
                }
                for row in st.session_state.comparison
            ],
            use_container_width=True,
            hide_index=True,
        )
st.caption(
    "Synthetic sensor data and simulated dynamics. Counts are selector activity, not energy."
)
