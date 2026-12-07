"""Live NeuroSafe cockpit for ROS 2 EEG, neuromorphic control and Gazebo telemetry."""

# ruff: noqa: I001

import math
import typing

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from neurosafe import live_telemetry


st.set_page_config(
    page_title="NeuroSafe Live Demonstration",
    page_icon="🧠",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1680px; padding-top: 1.25rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: #101c2b; border: 1px solid #263a50;
        padding: 12px 14px; border-radius: 12px;
    }
    [data-testid="stMetricLabel"] {color: #9eb2c8;}
    [data-testid="stMetricValue"] {color: #eef6ff;}
    div[data-testid="stVerticalBlockBorderWrapper"] {border-color: #263a50;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def create_ros_bridge() -> live_telemetry.RosTelemetryBridge | dict[str, str]:
    try:
        return live_telemetry.RosTelemetryBridge()
    except (ImportError, OSError, RuntimeError) as exc:
        return {"error": str(exc)}


def _number(value: typing.Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _add_box(
    figure: go.Figure,
    center: tuple[float, float, float],
    dimensions: tuple[float, float, float],
    *,
    yaw: float = 0.0,
    color: str,
    name: str,
    opacity: float = 1.0,
) -> None:
    cx, cy, cz = center
    length, width, height = dimensions
    local = [
        (-length / 2, -width / 2, -height / 2),
        (length / 2, -width / 2, -height / 2),
        (length / 2, width / 2, -height / 2),
        (-length / 2, width / 2, -height / 2),
        (-length / 2, -width / 2, height / 2),
        (length / 2, -width / 2, height / 2),
        (length / 2, width / 2, height / 2),
        (-length / 2, width / 2, height / 2),
    ]
    cosine, sine = math.cos(yaw), math.sin(yaw)
    x_values = [cx + x * cosine - y * sine for x, y, _ in local]
    y_values = [cy + x * sine + y * cosine for x, y, _ in local]
    z_values = [cz + z for _, _, z in local]
    faces = [
        (0, 2, 1), (0, 3, 2),
        (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4),
        (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6),
        (3, 0, 4), (3, 4, 7),
    ]
    figure.add_trace(
        go.Mesh3d(
            x=x_values,
            y=y_values,
            z=z_values,
            i=[face[0] for face in faces],
            j=[face[1] for face in faces],
            k=[face[2] for face in faces],
            color=color,
            opacity=opacity,
            flatshading=True,
            name=name,
            hovertemplate=f"{name}<extra></extra>",
            showscale=False,
        )
    )


def _add_cylinder(
    figure: go.Figure,
    center: tuple[float, float, float],
    radius: float,
    height: float,
    *,
    color: str,
    name: str,
) -> None:
    cx, cy, cz = center
    steps = 24
    angles = [2 * math.pi * index / steps for index in range(steps)]
    x_values = [cx + radius * math.cos(angle) for angle in angles]
    y_values = [cy + radius * math.sin(angle) for angle in angles]
    z_values = [cz - height / 2] * steps
    x_values += [cx + radius * math.cos(angle) for angle in angles]
    y_values += [cy + radius * math.sin(angle) for angle in angles]
    z_values += [cz + height / 2] * steps
    bottom_center, top_center = 2 * steps, 2 * steps + 1
    x_values += [cx, cx]
    y_values += [cy, cy]
    z_values += [cz - height / 2, cz + height / 2]
    faces: list[tuple[int, int, int]] = []
    for index in range(steps):
        following = (index + 1) % steps
        faces.extend(
            [
                (index, following, steps + following),
                (index, steps + following, steps + index),
                (bottom_center, following, index),
                (top_center, steps + index, steps + following),
            ]
        )
    figure.add_trace(
        go.Mesh3d(
            x=x_values,
            y=y_values,
            z=z_values,
            i=[face[0] for face in faces],
            j=[face[1] for face in faces],
            k=[face[2] for face in faces],
            color=color,
            name=name,
            flatshading=True,
            hovertemplate=f"{name}<extra></extra>",
            showscale=False,
        )
    )


def build_robot_scene(snapshot: dict[str, typing.Any]) -> go.Figure:
    """Render a lightweight 3D digital twin from the Gazebo world and live ROS telemetry."""

    figure = go.Figure()
    _add_box(
        figure,
        (0.0, 0.0, -0.02),
        (20.0, 20.0, 0.04),
        color="#253444",
        name="Gazebo ground plane",
        opacity=0.48,
    )
    _add_box(
        figure,
        (2.375, 0.0, 0.004),
        (2.35, 2.8, 0.008),
        color="#a66b24",
        name="Adaptive gain zone",
        opacity=0.30,
    )
    _add_box(
        figure,
        (2.0, 0.0, 0.35),
        (0.45, 1.1, 0.70),
        color="#a9433c",
        name="Gazebo obstacle",
    )
    _add_cylinder(
        figure,
        (0.5, 2.0, 0.30),
        0.35,
        0.60,
        color="#b88735",
        name="Side obstacle",
    )

    status = snapshot.get("status") or {}
    pose = snapshot.get("odometry") or {
        "x": 0.0,
        "y": 0.0,
        "z": 0.16,
        "heading": 0.0,
    }
    x, y, z = (_number(pose.get(key)) for key in ("x", "y", "z"))
    heading = _number(pose.get("heading"))
    _add_box(
        figure,
        (x, y, z),
        (0.55, 0.42, 0.18),
        yaw=heading,
        color="#2879c8",
        name="NeuroSafe robot body",
    )
    for side in (-1.0, 1.0):
        wheel_x = x - side * 0.25 * math.sin(heading)
        wheel_y = y + side * 0.25 * math.cos(heading)
        _add_box(
            figure,
            (wheel_x, wheel_y, z),
            (0.24, 0.05, 0.24),
            yaw=heading,
            color="#17212d",
            name="Drive wheel",
        )

    nose_x = x + 0.40 * math.cos(heading)
    nose_y = y + 0.40 * math.sin(heading)
    figure.add_trace(
        go.Scatter3d(
            x=[x, nose_x],
            y=[y, nose_y],
            z=[z + 0.13, z + 0.13],
            mode="lines+markers",
            line={"color": "#a8fff0", "width": 7},
            marker={"size": [2, 4]},
            name="Robot heading",
        )
    )

    if str(status.get("body_zone", "base")).lower() == "low_gain":
        figure.add_trace(
            go.Scatter3d(
                x=[x],
                y=[y],
                z=[z + 0.62],
                mode="text",
                text=["LOW-GAIN ADAPTATION ACTIVE"],
                textfont={"color": "#f4c16a", "size": 12},
                name="Adaptive body context",
            )
        )

    path = snapshot.get("path", [])
    if len(path) > 1:
        figure.add_trace(
            go.Scatter3d(
                x=[point["x"] for point in path],
                y=[point["y"] for point in path],
                z=[max(0.025, point["z"] - 0.12) for point in path],
                mode="lines",
                line={"color": "#36d6b2", "width": 5},
                name="Odometry trail",
            )
        )

    scan_points = live_telemetry.lidar_world_points(snapshot.get("scan"), pose)
    if scan_points:
        figure.add_trace(
            go.Scatter3d(
                x=[point[0] for point in scan_points],
                y=[point[1] for point in scan_points],
                z=[point[2] for point in scan_points],
                mode="markers",
                marker={"color": "#ff6b72", "size": 2.8, "opacity": 0.85},
                name="Live LiDAR returns",
            )
        )
        nearest_point = min(
            scan_points,
            key=lambda point: math.hypot(point[0] - x, point[1] - y),
        )
        nearest_distance = math.hypot(
            nearest_point[0] - x, nearest_point[1] - y
        )
        obstacle_color = "#ff4f5e" if nearest_distance < 0.8 else "#f2b85d"
        figure.add_trace(
            go.Scatter3d(
                x=[x, nearest_point[0]],
                y=[y, nearest_point[1]],
                z=[0.08, nearest_point[2]],
                mode="lines",
                line={"color": obstacle_color, "width": 4, "dash": "dash"},
                name="Nearest obstacle line",
            )
        )
        figure.add_trace(
            go.Scatter3d(
                x=[nearest_point[0]],
                y=[nearest_point[1]],
                z=[nearest_point[2]],
                mode="markers+text",
                marker={"color": obstacle_color, "size": 9, "symbol": "diamond"},
                text=[f"Nearest return {nearest_distance:.2f} m"],
                textposition="top center",
                name="Nearest obstacle",
            )
        )

    cmd_vel = snapshot.get("cmd_vel") or {}
    linear_command = _number(cmd_vel.get("linear_x_mps"))
    angular_command = _number(cmd_vel.get("angular_z_radps"))
    eeg_gate = str(status.get("eeg_gate_decision", "WAITING")).upper()
    motion_gate = str(
        status.get("motion_gate_decision", status.get("motor_decision", "WAITING"))
    ).upper()
    overall_gate = (
        "SAFE_STOP"
        if "SAFE_STOP" in (eeg_gate, motion_gate)
        else "RESTRICT"
        if "RESTRICT" in (eeg_gate, motion_gate)
        else "EXECUTE"
        if eeg_gate == motion_gate == "EXECUTE"
        else "WAITING"
    )
    motion_color = {
        "EXECUTE": "#43c6a4",
        "RESTRICT": "#f2b85d",
        "SAFE_STOP": "#ff5968",
    }.get(overall_gate, "#7c8da2")
    if abs(linear_command) > 0.01:
        travel = min(0.95, max(0.22, abs(linear_command) * 2.0))
        direction = 1.0 if linear_command >= 0 else -1.0
        end_x = x + direction * travel * math.cos(heading)
        end_y = y + direction * travel * math.sin(heading)
        figure.add_trace(
            go.Scatter3d(
                x=[x, end_x],
                y=[y, end_y],
                z=[0.12, 0.12],
                mode="lines+markers",
                line={"color": motion_color, "width": 8},
                marker={"size": [2, 7], "symbol": ["circle", "diamond"]},
                name="Live velocity command",
            )
        )
    if abs(angular_command) > 0.03:
        arc_angles = [
            heading + angular_command * 0.45 * index / 18
            for index in range(19)
        ]
        figure.add_trace(
            go.Scatter3d(
                x=[x + 0.48 * math.cos(angle) for angle in arc_angles],
                y=[y + 0.48 * math.sin(angle) for angle in arc_angles],
                z=[0.075] * len(arc_angles),
                mode="lines+markers",
                line={"color": motion_color, "width": 6},
                marker={"size": [0] * 18 + [6], "symbol": "diamond"},
                name="Live turning command",
            )
        )
    if overall_gate == "SAFE_STOP":
        ring_angles = [2 * math.pi * index / 48 for index in range(49)]
        figure.add_trace(
            go.Scatter3d(
                x=[x + 0.43 * math.cos(angle) for angle in ring_angles],
                y=[y + 0.43 * math.sin(angle) for angle in ring_angles],
                z=[0.07] * len(ring_angles),
                mode="lines",
                line={"color": "#ff5968", "width": 5},
                name="SafetyGate stop envelope",
            )
        )
    clearance = status.get("swept_clearance_m")
    safety_label = f"EEG gate: {eeg_gate} · Motion gate: {motion_gate}"
    if clearance is not None:
        safety_label += f" · swept clearance {_number(clearance):.2f} m"
    figure.add_trace(
        go.Scatter3d(
            x=[x],
            y=[y],
            z=[z + 0.84],
            mode="text",
            text=[safety_label],
            textfont={"color": motion_color, "size": 12},
            name="Live safety state",
        )
    )

    figure.add_trace(
        go.Scatter3d(
            x=[4.8],
            y=[0.0],
            z=[0.08],
            mode="markers+text",
            marker={"color": "#f4d16c", "size": 8, "symbol": "diamond"},
            text=["Goal"],
            textposition="top center",
            name="Delivery goal",
        )
    )
    figure.update_layout(
        template="plotly_dark",
        height=560,
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        paper_bgcolor="#0b1420",
        plot_bgcolor="#0b1420",
        legend={"orientation": "h", "y": -0.06},
        uirevision="neurosafe-live-scene",
        scene={
            "xaxis": {"title": "East (m)", "range": [-0.8, 5.4], "backgroundcolor": "#0b1420"},
            "yaxis": {"title": "North (m)", "range": [-2.4, 2.8], "backgroundcolor": "#0b1420"},
            "zaxis": {"title": "Height (m)", "range": [0, 1.2], "backgroundcolor": "#0b1420"},
            "aspectmode": "data",
            "camera": {"eye": {"x": 1.65, "y": -2.15, "z": 1.55}},
        },
    )
    return figure


def build_probability_figure(eeg: dict[str, typing.Any] | None) -> go.Figure:
    probabilities = dict((eeg or {}).get("probabilities", {}))
    if "REST" in probabilities and "STOP" not in probabilities:
        probabilities["STOP"] = probabilities.pop("REST")
    labels = ("STOP", "LEFT", "RIGHT")
    values = [_number(probabilities.get(label)) for label in labels]
    figure = go.Figure(
        go.Bar(
            x=["REST / STOP", "LEFT", "RIGHT"],
            y=values,
            marker_color=["#43c6a4", "#5da9f6", "#f2b85d"],
            text=[f"{value:.0%}" for value in values],
            textposition="outside",
        )
    )
    figure.update_layout(
        template="plotly_dark",
        height=245,
        margin={"l": 20, "r": 12, "t": 12, "b": 25},
        paper_bgcolor="#0b1420",
        plot_bgcolor="#0b1420",
        yaxis={"range": [0, 1.12], "title": "Probability"},
        showlegend=False,
    )
    return figure


def build_eeg_history_figure(rows: list[dict[str, typing.Any]]) -> go.Figure:
    figure = go.Figure()
    for key, label, color in (
        ("STOP", "REST / STOP", "#43c6a4"),
        ("LEFT", "LEFT", "#5da9f6"),
        ("RIGHT", "RIGHT", "#f2b85d"),
    ):
        figure.add_trace(
            go.Scatter(
                x=[row["elapsed_s"] for row in rows],
                y=[row.get(key, 0.0) for row in rows],
                mode="lines",
                name=label,
                line={"color": color, "width": 2},
            )
        )
    figure.update_layout(
        template="plotly_dark",
        height=290,
        margin={"l": 25, "r": 15, "t": 15, "b": 35},
        paper_bgcolor="#0b1420",
        plot_bgcolor="#0b1420",
        xaxis_title="Dashboard time (s)",
        yaxis={"title": "Probability", "range": [0, 1]},
        legend={"orientation": "h", "y": 1.12},
    )
    return figure


def build_adaptation_figure(rows: list[dict[str, typing.Any]]) -> go.Figure:
    figure = go.Figure()
    series = (
        ("body_forward_gain", "Learned forward gain", "#54c7a5"),
        ("body_turn_gain", "Learned turn gain", "#64a8f4"),
        ("plant_forward_scale", "Applied forward scale", "#e7b65b"),
        ("plant_turn_scale", "Applied turn scale", "#db8bc8"),
    )
    for key, label, color in series:
        available = [row for row in rows if row.get(key) is not None]
        if available:
            figure.add_trace(
                go.Scatter(
                    x=[row["elapsed_s"] for row in available],
                    y=[row[key] for row in available],
                    mode="lines",
                    name=label,
                    line={"color": color, "width": 2},
                )
            )
    phases = learning_phase_rows(rows)
    for key, label, colour in (
        ("before", "Before disturbance", "#5da9f6"),
        ("during", "Inside low-gain zone", "#f2b85d"),
        ("after", "After leaving zone", "#43c6a4"),
    ):
        phase = phases[key]
        if phase:
            x0 = _number(phase[0].get("elapsed_s"))
            x1 = _number(phase[-1].get("elapsed_s"))
            if x1 <= x0:
                x1 = x0 + 0.05
            figure.add_vrect(
                x0=x0,
                x1=x1,
                fillcolor=colour,
                opacity=0.08,
                line_width=0,
                annotation_text=label,
                annotation_position="top left",
                annotation_font_color=colour,
            )
    figure.update_layout(
        template="plotly_dark",
        height=350,
        margin={"l": 25, "r": 15, "t": 15, "b": 35},
        paper_bgcolor="#0b1420",
        plot_bgcolor="#0b1420",
        xaxis_title="Dashboard time (s)",
        yaxis_title="Gain / scale",
        legend={"orientation": "h", "y": 1.14},
    )
    return figure


def build_body_feedback_figure(rows: list[dict[str, typing.Any]]) -> go.Figure:
    """Compare body-model predicted motion with independently measured odometry."""

    figure = go.Figure()
    series = (
        ("body_predicted_forward_mps", "Predicted forward", "#5da9f6", "y"),
        ("body_measured_forward_mps", "Measured forward", "#43c6a4", "y"),
        ("body_predicted_turn_radps", "Predicted turn", "#e7b65b", "y2"),
        ("body_measured_turn_radps", "Measured turn", "#db8bc8", "y2"),
    )
    for key, label, color, axis in series:
        available = [row for row in rows if row.get(key) is not None]
        if available:
            figure.add_trace(
                go.Scatter(
                    x=[row["elapsed_s"] for row in available],
                    y=[row[key] for row in available],
                    mode="lines",
                    name=label,
                    yaxis=axis,
                    line={"color": color, "width": 2},
                )
            )
    figure.update_layout(
        template="plotly_dark",
        height=330,
        margin={"l": 35, "r": 45, "t": 20, "b": 35},
        paper_bgcolor="#0b1420",
        plot_bgcolor="#0b1420",
        xaxis_title="Dashboard time (s)",
        yaxis={"title": "Forward velocity (m/s)", "side": "left"},
        yaxis2={
            "title": "Turn velocity (rad/s)",
            "overlaying": "y",
            "side": "right",
            "showgrid": False,
        },
        legend={"orientation": "h", "y": 1.14},
    )
    return figure


def build_neural_figure(rows: list[dict[str, typing.Any]]) -> go.Figure:
    figure = go.Figure()
    for key, label, color in (
        ("spiking_events", "Encoded events", "#5da9f6"),
        ("spikes", "Spikes", "#43c6a4"),
        ("spiking_updates", "Selector updates", "#f2b85d"),
    ):
        available = [row for row in rows if row.get(key) is not None]
        if available:
            figure.add_trace(
                go.Scatter(
                    x=[row["elapsed_s"] for row in available],
                    y=[row[key] for row in available],
                    mode="lines",
                    name=label,
                    line={"color": color, "width": 2},
                )
            )
    figure.update_layout(
        template="plotly_dark",
        height=290,
        margin={"l": 25, "r": 15, "t": 15, "b": 35},
        paper_bgcolor="#0b1420",
        plot_bgcolor="#0b1420",
        xaxis_title="Dashboard time (s)",
        yaxis_title="Cumulative count",
        legend={"orientation": "h", "y": 1.14},
    )
    return figure


def build_eeg_rate_code_figure(activity: dict[str, typing.Any]) -> go.Figure:
    """Show classifier probabilities as a deterministic software rate-code pulse train."""

    rate_code = activity.get("input_rate_code", {})
    figure = go.Figure()
    labels = ("STOP", "LEFT", "RIGHT")
    colours = {"STOP": "#43c6a4", "LEFT": "#5da9f6", "RIGHT": "#f2b85d"}
    for label in labels:
        encoded = rate_code.get(label, {})
        bins = encoded.get("bins", [False] * 12)
        if len(bins) != 12:
            bins = [False] * 12
        figure.add_trace(
            go.Scatter(
                x=list(range(12)),
                y=[label] * 12,
                mode="markers",
                name=label,
                marker={
                    "size": 13,
                    "color": [
                        colours[label] if active else "#26384b" for active in bins
                    ],
                    "symbol": "circle",
                    "line": {"color": "#dbe8f5", "width": 0.5},
                },
                customdata=[
                    [bool(active), _number(encoded.get("probability"))]
                    for active in bins
                ],
                hovertemplate=(
                    "%{y} · slot %{x}<br>event: %{customdata[0]}"
                    "<br>classifier probability: %{customdata[1]:.1%}<extra></extra>"
                ),
            )
        )
    figure.update_layout(
        template="plotly_dark",
        height=190,
        margin={"l": 20, "r": 12, "t": 10, "b": 20},
        paper_bgcolor="#0b1420",
        plot_bgcolor="#0b1420",
        xaxis={"title": "Rate-code time slots", "tickmode": "linear", "dtick": 1},
        yaxis={"title": "", "categoryorder": "array", "categoryarray": list(labels), "autorange": "reversed"},
        legend={"orientation": "h", "y": 1.15},
    )
    return figure


def build_neural_network_figure(activity: dict[str, typing.Any]) -> go.Figure:
    """Visualise EEG input channels and the controller's actual spiking skill neurons."""

    probabilities = activity.get("input_probabilities", {})
    potentials = activity.get("membrane_potentials", {})
    scores = activity.get("candidate_scores", {})
    weighted_scores = activity.get("weighted_candidate_scores", {})
    weights = activity.get("synaptic_weights", {})
    fired = set(activity.get("fired_neurons", []))
    selected = str(activity.get("selected_neuron", "wait"))
    gated_intent = str(activity.get("gated_intent", "WAITING")).upper()
    gate_decision = str(activity.get("eeg_gate_decision", "SAFE_STOP")).upper()
    gate_open = gate_decision in {"EXECUTE", "RESTRICT"}
    input_positions = {"STOP": (0.0, 1.2), "LEFT": (0.0, 0.0), "RIGHT": (0.0, -1.2)}
    motor_positions = {
        "wait": (2.5, 1.8),
        "advance": (2.5, 1.0),
        "arc_left": (2.5, 0.2),
        "arc_right": (2.5, -0.6),
        "pivot_left": (2.5, -1.4),
        "pivot_right": (2.5, -2.2),
    }
    pathway = (
        ("STOP", "wait"),
        ("LEFT", "arc_left"),
        ("LEFT", "pivot_left"),
        ("RIGHT", "arc_right"),
        ("RIGHT", "pivot_right"),
    )
    input_colours = {"STOP": "#43c6a4", "LEFT": "#5da9f6", "RIGHT": "#f2b85d"}
    figure = go.Figure()
    for source, target in pathway:
        source_x, source_y = input_positions[source]
        target_x, target_y = motor_positions[target]
        event_count = _number(
            (activity.get("input_rate_code", {}).get(source, {}) or {}).get("event_count")
        )
        gate_approved = gate_open and gated_intent == source
        edge_colour = (
            input_colours[source] if gate_approved
            else "#718096" if event_count > 0
            else "#34465a"
        )
        figure.add_trace(
            go.Scatter(
                x=[source_x, target_x, None],
                y=[source_y, target_y, None],
                mode="lines",
                line={
                    "color": edge_colour,
                    "width": 4 if gate_approved else 2 if event_count > 0 else 1,
                    "dash": "solid" if gate_approved else "dot",
                },
                hoverinfo="skip",
                showlegend=False,
            )
        )
    input_labels = ("STOP", "LEFT", "RIGHT")
    figure.add_trace(
        go.Scatter(
            x=[input_positions[label][0] for label in input_labels],
            y=[input_positions[label][1] for label in input_labels],
            mode="markers+text",
            text=[
                f"{label}  {_number(probabilities.get(label)):.0%}"
                for label in input_labels
            ],
            textposition="middle left",
            marker={
                "size": [
                    20 + 25 * _number(probabilities.get(label))
                    for label in input_labels
                ],
                "color": [input_colours[label] for label in input_labels],
                "line": {"color": "#eaf3fb", "width": 1.2},
            },
            name="EEG input channels",
            hovertemplate="%{text}<extra>Classifier input</extra>",
        )
    )
    motor_labels = tuple(motor_positions)
    motor_colours = [
        "#ffcf70" if label in fired else
        "#43c6a4" if label == selected else
        "#344b63"
        for label in motor_labels
    ]
    figure.add_trace(
        go.Scatter(
            x=[motor_positions[label][0] for label in motor_labels],
            y=[motor_positions[label][1] for label in motor_labels],
            mode="markers+text",
            text=[
                f"{label} · V={_number(potentials.get(label)):.2f} · W={_number(weights.get(label), 1.0):.2f}"
                for label in motor_labels
            ],
            textposition="middle right",
            marker={
                "size": [
                    17 + min(22, 24 * _number(potentials.get(label)))
                    for label in motor_labels
                ],
                "color": motor_colours,
                "line": {"color": "#eaf3fb", "width": 1.1},
            },
            customdata=[
                [
                    _number(scores.get(label)),
                    _number(potentials.get(label)),
                    _number(weighted_scores.get(label), _number(scores.get(label))),
                    _number(weights.get(label), 1.0),
                    label in fired,
                    label == selected,
                ]
                for label in motor_labels
            ],
            name="Spiking motor neurons",
            hovertemplate=(
                "%{text}<br>candidate score: %{customdata[0]:.3f}"
                "<br>membrane potential: %{customdata[1]:.3f}"
                "<br>plasticity-adjusted drive: %{customdata[2]:.3f}"
                "<br>synaptic weight: %{customdata[3]:.3f}"
                "<br>fired this update: %{customdata[4]}"
                "<br>selected: %{customdata[5]}<extra></extra>"
            ),
        )
    )
    figure.add_annotation(x=0.0, y=2.0, text="EEG input", showarrow=False, font={"color": "#9eb2c8"})
    figure.add_annotation(
        x=1.25,
        y=2.0,
        text=f"SafetyGate · {gated_intent}",
        showarrow=False,
        font={"color": "#43c6a4" if gate_open else "#ff5968"},
    )
    figure.add_annotation(x=2.5, y=2.45, text="Motor skill population", showarrow=False, font={"color": "#9eb2c8"})
    figure.update_layout(
        template="plotly_dark",
        height=460,
        margin={"l": 25, "r": 35, "t": 35, "b": 15},
        paper_bgcolor="#0b1420",
        plot_bgcolor="#0b1420",
        showlegend=True,
        legend={"orientation": "h", "y": -0.08},
        xaxis={"visible": False, "range": [-0.7, 3.6]},
        yaxis={"visible": False, "range": [-2.65, 2.7], "scaleanchor": "x", "scaleratio": 0.8},
    )
    return figure


def build_plasticity_figure(rows: list[dict[str, typing.Any]]) -> go.Figure:
    """Plot learned software synaptic weights for each motor-skill channel."""

    figure = go.Figure()
    skills = ("advance", "arc_left", "arc_right", "pivot_left", "pivot_right")
    has_data = False
    for skill in skills:
        samples = []
        for row in rows:
            activity = row.get("neural_activity") or {}
            weights = activity.get("synaptic_weights") or {}
            weight = _number(weights.get(skill), float("nan"))
            if math.isfinite(weight):
                samples.append((row.get("elapsed_s", 0.0), weight))
        if samples:
            has_data = True
            figure.add_trace(
                go.Scatter(
                    x=[sample[0] for sample in samples],
                    y=[sample[1] for sample in samples],
                    mode="lines",
                    line={"width": 2},
                    name=skill,
                )
            )
    figure.add_hline(y=1.0, line_dash="dash", line_color="#9eb2c8")
    if not has_data:
        figure.add_annotation(
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            text="Waiting for embodied motor feedback",
            showarrow=False,
            font={"color": "#9eb2c8"},
        )
    figure.update_layout(
        template="plotly_dark",
        height=285,
        margin={"l": 35, "r": 20, "t": 15, "b": 35},
        paper_bgcolor="#0b1420",
        plot_bgcolor="#0b1420",
        xaxis_title="Dashboard time (s)",
        yaxis_title="Learned skill weight",
        yaxis={"range": [0.72, 1.28]},
        legend={"orientation": "h", "y": 1.12},
    )
    return figure


def _reason_text(value: typing.Any) -> str:
    if isinstance(value, list):
        return "; ".join(str(item) for item in value)
    return str(value or "")


def build_safety_history_figure(rows: list[dict[str, typing.Any]]) -> go.Figure:
    """Plot the two independent gate decisions over the same live timeline."""

    levels = {"SAFE_STOP": 0, "RESTRICT": 1, "EXECUTE": 2}
    figure = go.Figure()
    for key, label, colour in (
        ("eeg_gate_decision", "EEG input gate", "#5da9f6"),
        ("motion_gate_decision", "Motion safety gate", "#f2b85d"),
    ):
        available = [
            row for row in rows
            if str(row.get(key, "")).upper() in levels
        ]
        if available:
            figure.add_trace(
                go.Scatter(
                    x=[row["elapsed_s"] for row in available],
                    y=[levels[str(row[key]).upper()] for row in available],
                    mode="lines+markers",
                    line={"color": colour, "width": 2, "shape": "hv"},
                    marker={"size": 5},
                    name=label,
                    customdata=[
                        _reason_text(
                            row.get("eeg_gate_reasons", [])
                            if key == "eeg_gate_decision"
                            else row.get("motion_gate_reason", "")
                        )
                        for row in available
                    ],
                    hovertemplate="%{x:.2f} s · %{y}<br>%{customdata}<extra></extra>",
                )
            )
    figure.update_layout(
        template="plotly_dark",
        height=245,
        margin={"l": 25, "r": 15, "t": 10, "b": 30},
        paper_bgcolor="#0b1420",
        plot_bgcolor="#0b1420",
        xaxis_title="Dashboard time (s)",
        yaxis={
            "title": "Gate state",
            "tickmode": "array",
            "tickvals": [0, 1, 2],
            "ticktext": ["SAFE STOP", "RESTRICT", "EXECUTE"],
            "range": [-0.3, 2.3],
        },
        legend={"orientation": "h", "y": 1.14},
    )
    return figure


def learning_phase_rows(rows: list[dict[str, typing.Any]]) -> dict[str, list[dict[str, typing.Any]]]:
    """Split a replay into the observed pre-disturbance, low-gain and post-zone phases."""

    if not rows:
        return {"before": [], "during": [], "after": []}
    low_gain_indices = [
        index for index, row in enumerate(rows)
        if str(row.get("body_zone", "base")).lower() == "low_gain"
    ]
    if not low_gain_indices:
        return {"before": list(rows), "during": [], "after": []}
    first, last = low_gain_indices[0], low_gain_indices[-1]
    return {
        "before": list(rows[:first]),
        "during": list(rows[first:last + 1]),
        "after": list(rows[last + 1:]),
    }


def _phase_mean(rows: list[dict[str, typing.Any]], key: str) -> float | None:
    values = [_number(row.get(key), float("nan")) for row in rows]
    finite = [value for value in values if math.isfinite(value)]
    return sum(finite) / len(finite) if finite else None


def _age_label(age: float | None) -> str:
    return "No data" if age is None else f"{age:.2f} s"


def _decision_color(value: str) -> str:
    upper = value.upper()
    if "STOP" in upper or "REJECT" in upper or "BLOCK" in upper:
        return "red"
    if "RESTRICT" in upper or "WAIT" in upper:
        return "orange"
    if "EXECUTE" in upper:
        return "green"
    return "gray"


st.title("🧠 NeuroSafe Live Demonstration")
st.caption(
    "Recorded EEG prediction → independent SafetyGate → event-driven spiking selector → "
    "adaptive body model → 3D Gazebo robot"
)
st.caption(
    "Research replay mode: recorded EEG predictions drive a simulated Gazebo robot; "
    "LiDAR and odometry are simulated, not measurements from a physical robot."
)

bridge = create_ros_bridge()

with st.sidebar:
    st.header("Live connection")
    auto_refresh = st.toggle("Auto-refresh", value=True)
    refresh_rate = st.select_slider(
        "Refresh interval",
        options=[0.1, 0.25, 0.5, 1.0],
        value=0.25,
        format_func=lambda value: f"{value:g} s",
        disabled=not auto_refresh,
    )
    stale_after = st.slider("Stale-data threshold", 0.5, 5.0, 1.5, 0.25)
    st.divider()
    st.caption("ROS 2 topics")
    for label, topic in live_telemetry.TOPICS.items():
        st.code(f"{label}: {topic}", language=None)
    if st.button("Reconnect ROS 2", use_container_width=True):
        if not isinstance(bridge, dict):
            bridge.close()
        create_ros_bridge.clear()
        st.rerun()

if isinstance(bridge, dict):
    st.error("ROS 2 is not available in this Python environment.")
    st.write(bridge["error"])
    st.subheader("Start the dashboard in the ROS 2 Jazzy environment")
    st.code(
        """source /opt/ros/jazzy/setup.bash
source ros2_ws/install/setup.bash
python -m pip install -e ".[dashboard]"
python -m streamlit run app/embodied_simulator.py""",
        language="bash",
    )
    st.info(
        "The Live Demonstration page appears in the Streamlit navigation. "
        "Run the Gazebo launch in another terminal, using the EEG replay CSV and "
        "SafetyGate configuration described in docs/ros2_gazebo.md."
    )
    st.plotly_chart(build_robot_scene({}), use_container_width=True, theme=None)
    st.caption(
        "Static 3D scene preview only. No EEG, LiDAR, odometry or robot-motion data "
        "is being received in this environment."
    )
    st.stop()


@st.fragment(run_every=refresh_rate if auto_refresh else None)
def live_dashboard() -> None:
    snapshot = bridge.snapshot()
    ages = snapshot["ages_s"]
    status = snapshot.get("status") or {}
    eeg = snapshot.get("eeg") or {}
    odometry = snapshot.get("odometry") or {}
    cmd_vel = snapshot.get("cmd_vel") or {}
    history = snapshot.get("history", [])
    eeg_history = snapshot.get("eeg_history", [])

    status_age = ages.get("status")
    required_streams = ("eeg", "status", "scan", "odometry", "cmd_vel")
    stale_streams = [
        key for key in required_streams
        if ages.get(key) is None or ages[key] > stale_after
    ]
    is_live = not stale_streams
    if is_live:
        st.success(
            f"ROS 2 control and sensor streams live · status age {status_age:.2f} s"
        )
    elif any(ages.get(key) is not None for key in required_streams):
        labels = ", ".join(stale_streams)
        st.warning(f"Waiting for fresh required streams: {labels}")
    else:
        st.info(
            "Waiting for ROS 2 topics. Start the Gazebo launch and EEG replay in another terminal."
        )

    command = str(eeg.get("command", status.get("requested_command", "WAITING"))).upper()
    if command == "STOP":
        command_label = "REST / STOP"
    else:
        command_label = command
    confidence = _number(
        status.get("eeg_confidence"),
        max((eeg.get("probabilities") or {}).values(), default=0.0),
    )
    gate_decision = str(status.get("eeg_gate_decision", "WAITING")).upper()
    motor_decision = str(status.get("motion_gate_decision", status.get("motor_decision", "WAITING"))).upper()
    neural_activity = status.get("neural_activity") or {}
    swept_clearance = status.get("swept_clearance_m")
    nearest_return = status.get("closest_obstacle_m")
    speed = _number(
        status.get("linear_x_mps"),
        _number(cmd_vel.get("linear_x_mps"), _number(odometry.get("linear_x_mps"))),
    )
    metrics = st.columns(6)
    metrics[0].metric("Decoded EEG command", command_label)
    metrics[1].metric("EEG confidence", f"{confidence:.1%}")
    metrics[2].metric("EEG input gate", gate_decision)
    metrics[3].metric("Motion SafetyGate", motor_decision)
    metrics[4].metric("Robot speed", f"{speed:.3f} m/s")
    metrics[5].metric(
        "Swept clearance",
        f"{_number(swept_clearance):.2f} m" if swept_clearance is not None else "N/A",
    )

    pipeline = st.columns(5)
    pipeline[0].metric("EEG prediction", command_label)
    pipeline[1].metric("Intent after gate", status.get("gated_intent", "WAITING"))
    pipeline[2].metric("Spiking motor skill", status.get("motor_skill", "WAITING"))
    pipeline[3].metric("Motor decision", motor_decision)
    pipeline[4].metric("Body context", status.get("body_zone", "WAITING"))

    cockpit, learning, diagnostics = st.tabs(
        ["3D live cockpit", "Neural activity & body learning", "Sensors & decision audit"]
    )

    with cockpit:
        scene_col, eeg_col = st.columns([1.7, 1.0], gap="large")
        with scene_col:
            st.subheader("3D Gazebo digital twin")
            st.plotly_chart(
                build_robot_scene(snapshot),
                use_container_width=True,
                theme=None,
                config={"displaylogo": False, "scrollZoom": True},
            )
            st.caption(
                "3D reconstruction from Gazebo world geometry, live odometry and LiDAR returns. "
                "This is not a camera feed from Gazebo."
            )
        with eeg_col:
            st.subheader("Decoded EEG probabilities")
            st.plotly_chart(
                build_probability_figure(eeg),
                use_container_width=True,
                theme=None,
                config={"displaylogo": False},
            )
            st.caption(
                f"Participant: {eeg.get('participant', 'not reported')} · "
                f"Trial: {eeg.get('trial', 'not reported')}"
            )
            st.subheader("Two-stage SafetyGate decisions")
            gate_columns = st.columns(2)
            gate_columns[0].metric("EEG intent gate", gate_decision)
            gate_columns[1].metric("Motion clearance gate", motor_decision)
            st.markdown(
                f"**EEG gate:** :{_decision_color(gate_decision)}[{gate_decision}]"
            )
            st.markdown(
                f"**Motion gate:** :{_decision_color(motor_decision)}[{motor_decision}]"
            )
            if nearest_return is not None:
                st.caption(f"Nearest LiDAR return: {_number(nearest_return):.2f} m")
            if swept_clearance is not None:
                st.caption(f"Predicted swept-path clearance: {_number(swept_clearance):.2f} m")
            eeg_reasons = status.get("eeg_gate_reasons", status.get("reasons", []))
            if isinstance(eeg_reasons, str):
                eeg_reasons = [eeg_reasons]
            if eeg_reasons:
                st.write("EEG gate reasons")
                for reason in eeg_reasons:
                    st.write(f"• {reason}")
            st.write(f"Motor skill: **{status.get('motor_skill', 'not reported')}**")
            st.write(status.get("motion_gate_reason", status.get("motor_reason", "Waiting for motion gate.")))

    with learning:
        st.subheader("1. EEG signal encoding")
        st.plotly_chart(
            build_eeg_rate_code_figure(neural_activity),
            use_container_width=True,
            theme=None,
            config={"displaylogo": False},
        )
        st.caption(
            "Twelve deterministic rate-code slots show the recorded classifier probabilities. "
            "The accepted LEFT / RIGHT rate also modulates the motor-cell input after SafetyGate. "
            "These are software events, not raw EEG samples."
        )
        st.subheader("2. Active spiking motor-cell population")
        st.plotly_chart(
            build_neural_network_figure(neural_activity),
            use_container_width=True,
            theme=None,
            config={"displaylogo": False},
        )
        active_cells = neural_activity.get("fired_neurons", [])
        selected_cell = neural_activity.get("selected_neuron", "wait")
        spike_age = neural_activity.get("last_spike_age_s")
        cell_metrics = st.columns(4)
        cell_metrics[0].metric("Cells fired at last update", len(active_cells))
        cell_metrics[1].metric("Selected motor cell", selected_cell)
        cell_metrics[2].metric(
            "Gate-approved EEG drive",
            f"{_number(neural_activity.get('gated_intent_rate')):.2f}",
        )
        cell_metrics[3].metric(
            "Last spike age",
            f"{_number(spike_age):.2f} s" if spike_age is not None else "No spike yet",
        )
        st.caption(
            "The rate-coded LEFT / RIGHT intensity modulates the gate-approved motor-candidate "
            "score that drives SpikeSelector. Motor-cell firing and membrane potentials are "
            "software controller state, not measurements from biological neurons."
        )
        st.divider()
        st.subheader("3. Event-driven spiking motor selector")
        neural_metrics = st.columns(4)
        neural_metrics[0].metric("Spiking events", int(_number(status.get("spiking_events"))))
        neural_metrics[1].metric("Spikes", int(_number(status.get("spikes"))))
        neural_metrics[2].metric("Selector updates", int(_number(status.get("spiking_updates"))))
        neural_metrics[3].metric(
            "Body-model updates", int(_number(status.get("body_model_updates")))
        )
        st.plotly_chart(
            build_neural_figure(history),
            use_container_width=True,
            theme=None,
            config={"displaylogo": False},
        )
        st.caption(
            "Cumulative selector counters are reported by the ROS motor node. Individual skill "
            "neuron identities, membrane potentials and the latest firing event are shown above."
        )
        st.divider()
        st.subheader("4. Reward-modulated synaptic plasticity")
        skill_weights = neural_activity.get("synaptic_weights", {})
        numeric_weights = [
            _number(skill_weights.get(skill), float("nan"))
            for skill in ("advance", "arc_left", "arc_right", "pivot_left", "pivot_right")
        ]
        numeric_weights = [value for value in numeric_weights if math.isfinite(value)]
        plasticity_metrics = st.columns(5)
        plasticity_metrics[0].metric(
            "Plasticity mode", "ON" if neural_activity.get("plasticity_enabled", True) else "OFF"
        )
        plasticity_metrics[1].metric(
            "Synaptic updates", int(_number(neural_activity.get("plasticity_updates")))
        )
        last_reward = neural_activity.get("last_motor_reward")
        plasticity_metrics[2].metric(
            "Last motor reward",
            f"{_number(last_reward):+.3f}" if last_reward is not None else "Waiting",
        )
        plasticity_metrics[3].metric(
            "Minimum skill weight",
            f"{min(numeric_weights):.3f}" if numeric_weights else "Waiting",
        )
        plasticity_metrics[4].metric(
            "Maximum skill weight",
            f"{max(numeric_weights):.3f}" if numeric_weights else "Waiting",
        )
        st.plotly_chart(
            build_plasticity_figure(history),
            use_container_width=True,
            theme=None,
            config={"displaylogo": False},
        )
        st.caption(
            "Weights change only after fresh odometry confirms progress toward the current "
            "waypoint and heading alignment. Safety stops discard pending eligibility traces. "
            "These are bounded software learning weights, not biological synapse measurements."
        )
        st.divider()
        st.subheader("Adaptive body model")
        body_metrics = st.columns(4)
        body_metrics[0].metric(
            "Learned forward gain", f"{_number(status.get('body_forward_gain'), 1.0):.3f}"
        )
        body_metrics[1].metric(
            "Learned turn gain", f"{_number(status.get('body_turn_gain'), 1.0):.3f}"
        )
        body_metrics[2].metric(
            "Applied forward scale", f"{_number(status.get('plant_forward_scale'), 1.0):.3f}"
        )
        body_metrics[3].metric(
            "Applied turn scale", f"{_number(status.get('plant_turn_scale'), 1.0):.3f}"
        )
        st.plotly_chart(
            build_adaptation_figure(history),
            use_container_width=True,
            theme=None,
            config={"displaylogo": False},
        )
        st.caption(
            "The amber Gazebo zone injects a software actuator-gain change. "
            "The learned body gains are estimated from simulated odometry feedback."
        )
        phases = learning_phase_rows(history)
        phase_titles = (
            ("before", "Before disturbance"),
            ("during", "Inside disturbance zone"),
            ("after", "After leaving disturbance zone"),
        )
        phase_columns = st.columns(3)
        for column, (phase_key, phase_title) in zip(phase_columns, phase_titles):
            phase = phases[phase_key]
            with column:
                st.metric(f"{phase_title} · samples", len(phase))
                forward_gain = _phase_mean(phase, "body_forward_gain")
                turn_gain = _phase_mean(phase, "body_turn_gain")
                st.caption(
                    f"Mean forward gain: {forward_gain:.3f}"
                    if forward_gain is not None else "Forward gain: not observed yet"
                )
                st.caption(
                    f"Mean turn gain: {turn_gain:.3f}"
                    if turn_gain is not None else "Turn gain: not observed yet"
                )
        st.subheader("Predicted motion vs measured odometry")
        forward_prediction = status.get("body_predicted_forward_mps")
        forward_measurement = status.get("body_measured_forward_mps")
        turn_prediction = status.get("body_predicted_turn_radps")
        turn_measurement = status.get("body_measured_turn_radps")
        feedback_metrics = st.columns(4)
        feedback_metrics[0].metric(
            "Predicted forward",
            f"{_number(forward_prediction):.3f} m/s"
            if forward_prediction is not None else "Waiting",
        )
        feedback_metrics[1].metric(
            "Measured forward",
            f"{_number(forward_measurement):.3f} m/s"
            if forward_measurement is not None else "Waiting",
        )
        feedback_metrics[2].metric(
            "Predicted turn",
            f"{_number(turn_prediction):.3f} rad/s"
            if turn_prediction is not None else "Waiting",
        )
        feedback_metrics[3].metric(
            "Measured turn",
            f"{_number(turn_measurement):.3f} rad/s"
            if turn_measurement is not None else "Waiting",
        )
        st.plotly_chart(
            build_body_feedback_figure(history),
            use_container_width=True,
            theme=None,
            config={"displaylogo": False},
        )
        if eeg_history:
            st.subheader("EEG command probability over replay")
            st.plotly_chart(
                build_eeg_history_figure(eeg_history),
                use_container_width=True,
                theme=None,
            )

    with diagnostics:
        st.subheader("Sensor freshness")
        topic_rows = []
        labels = {
            "eeg": "EEG prediction",
            "status": "Safety and motor status",
            "scan": "LiDAR scan",
            "odometry": "Odometry",
            "cmd_vel": "Velocity command",
        }
        for key, label in labels.items():
            age = ages.get(key)
            state = "NO DATA" if age is None else ("LIVE" if age <= stale_after else "STALE")
            topic_rows.append(
                {
                    "Stream": label,
                    "ROS topic": live_telemetry.TOPICS[key],
                    "Age": _age_label(age),
                    "State": state,
                }
            )
        st.dataframe(pd.DataFrame(topic_rows), use_container_width=True, hide_index=True)

        st.subheader("SafetyGate event timeline")
        st.plotly_chart(
            build_safety_history_figure(history),
            use_container_width=True,
            theme=None,
            config={"displaylogo": False},
        )
        st.caption(
            "The input gate evaluates the EEG prediction. The motion gate independently "
            "checks sensor freshness, obstacle clearance and the proposed swept path."
        )

        st.subheader("LiDAR and motion")
        sensor_metrics = st.columns(5)
        sensor_metrics[0].metric(
            "Valid LiDAR beams",
            f"{int(_number(status.get('lidar_valid_beams')))}/"
            f"{int(_number(status.get('lidar_total_beams')))}",
        )
        sensor_metrics[1].metric(
            "Nearest return",
            (
                f"{_number(status.get('closest_obstacle_m')):.2f} m"
                if status.get("closest_obstacle_m") is not None
                else "Not reported"
            ),
        )
        sensor_metrics[2].metric(
            "Odometry age",
            _age_label(ages.get("odometry")),
        )
        sensor_metrics[3].metric(
            "Scan age",
            _age_label(ages.get("scan")),
        )
        sensor_metrics[4].metric(
            "Swept-path clearance",
            f"{_number(swept_clearance):.2f} m"
            if swept_clearance is not None else "Not reported",
        )
        motion_col, eeg_health_col = st.columns(2)
        with motion_col:
            st.write("**Odometry**")
            st.json(odometry if odometry else {"state": "waiting"})
            st.write("**Published velocity**")
            st.json(cmd_vel if cmd_vel else {"state": "waiting"})
        with eeg_health_col:
            st.write("**EEG and gate diagnostics**")
            st.json(
                {
                    "confidence": status.get("eeg_confidence"),
                    "entropy": status.get("eeg_entropy"),
                    "EEG age (s)": status.get("eeg_age_s"),
                    "gate reasons": status.get("eeg_gate_reasons", status.get("reasons", [])),
                }
            )
            st.write("**Latest status payload**")
            st.json(status if status else {"state": "waiting"})

        if snapshot.get("errors"):
            with st.expander("Subscriber warnings"):
                for error in snapshot["errors"]:
                    st.warning(error)

        if history:
            st.download_button(
                "Download live status history (CSV)",
                pd.DataFrame(history).to_csv(index=False),
                file_name="neurosafe_live_status.csv",
                mime="text/csv",
            )
        if st.button("Clear dashboard history"):
            bridge.buffer.reset_history()
            st.rerun()


live_dashboard()
