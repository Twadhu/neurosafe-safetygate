"""Plotly 3D articulated upper-limb animation."""

from __future__ import annotations

from typing import Any

import numpy as np

from .kinematics import arm_forward_kinematics
from .replay import ReplayResult


LEFT_COLOR = "#34d9c3"
RIGHT_COLOR = "#f4ad52"
JOINT_COLOR = "#dce5f2"
BODY_COLOR = "#64748b"


def _line_coordinates(lines: list[np.ndarray]) -> tuple[list[float | None], list[float | None], list[float | None]]:
    x: list[float | None] = []
    y: list[float | None] = []
    z: list[float | None] = []
    for line in lines:
        for point in line:
            x.append(float(point[0]))
            y.append(float(point[1]))
            z.append(float(point[2]))
        x.append(None)
        y.append(None)
        z.append(None)
    return x, y, z


def _arm_trace_data(pose, side: str, color: str) -> list[Any]:
    import plotly.graph_objects as go

    skeleton = arm_forward_kinematics(pose, side)
    bone_lines = [line for name, line in skeleton.bones if name in {"upper_arm", "forearm", "palm"}]
    finger_lines = [line for name, line in skeleton.bones if name not in {"upper_arm", "forearm", "palm"}]
    bx, by, bz = _line_coordinates(bone_lines)
    fx, fy, fz = _line_coordinates(finger_lines)
    return [
        go.Scatter3d(
            x=bx,
            y=by,
            z=bz,
            mode="lines",
            line={"color": color, "width": 15},
            name=f"{side.title()} arm",
            hoverinfo="name",
        ),
        go.Scatter3d(
            x=fx,
            y=fy,
            z=fz,
            mode="lines",
            line={"color": color, "width": 7},
            name=f"{side.title()} fingers",
            hoverinfo="name",
        ),
        go.Scatter3d(
            x=skeleton.joints[:, 0],
            y=skeleton.joints[:, 1],
            z=skeleton.joints[:, 2],
            mode="markers",
            marker={"size": 6, "color": JOINT_COLOR, "line": {"color": color, "width": 2}},
            name=f"{side.title()} joints",
            hoverinfo="skip",
        ),
    ]


def _body_trace() -> Any:
    import plotly.graph_objects as go

    return go.Scatter3d(
        x=[0, 0, 0, None, -0.48, 0.48, None, 0, 0],
        y=[0, 0, 0, None, 0, 0, None, 0, 0],
        z=[0.45, 0.95, 1.42, None, 1.42, 1.42, None, 1.42, 1.58],
        mode="lines+markers",
        line={"color": BODY_COLOR, "width": 24},
        marker={"size": [4, 4, 4, 4, 4, 4, 4, 4, 8], "color": BODY_COLOR},
        name="Robot torso",
        hoverinfo="name",
    )


def build_robot_figure(replay: ReplayResult, playback_speed: float = 1.0) -> Any:
    """Create an interactive 3D figure with built-in play, pause, and timeline."""
    import plotly.graph_objects as go

    if playback_speed <= 0:
        raise ValueError("Playback speed must be positive")
    first = replay.frames[0].pose
    initial_traces = [
        _body_trace(),
        *_arm_trace_data(first.left, "LEFT", LEFT_COLOR),
        *_arm_trace_data(first.right, "RIGHT", RIGHT_COLOR),
    ]
    frame_objects = []
    for index, frame in enumerate(replay.frames):
        trace_data = [
            *_arm_trace_data(frame.pose.left, "LEFT", LEFT_COLOR),
            *_arm_trace_data(frame.pose.right, "RIGHT", RIGHT_COLOR),
        ]
        frame_objects.append(
            go.Frame(
                name=str(index),
                data=trace_data,
                traces=[1, 2, 3, 4, 5, 6],
                layout=go.Layout(
                    title_text=(
                        f"NEUROSAFE ROBOTICS STUDIO · {replay.signal_name} "
                        f"· {frame.time_s:.1f}s"
                    )
                ),
            )
        )

    step_size = max(1, len(replay.frames) // 36)
    slider_steps = [
        {
            "method": "animate",
            "label": f"{replay.frames[index].time_s:.1f}s",
            "args": [
                [str(index)],
                {
                    "mode": "immediate",
                    "frame": {"duration": 0, "redraw": True},
                    "transition": {"duration": 0},
                },
            ],
        }
        for index in range(0, len(replay.frames), step_size)
    ]
    if slider_steps[-1]["args"][0][0] != str(len(replay.frames) - 1):
        index = len(replay.frames) - 1
        slider_steps.append(
            {
                "method": "animate",
                "label": f"{replay.frames[index].time_s:.1f}s",
                "args": [[str(index)], {"mode": "immediate", "frame": {"duration": 0}}],
            }
        )

    figure = go.Figure(data=initial_traces, frames=frame_objects)
    frame_duration = max(20, int(1000 / replay.fps / playback_speed))
    figure.update_layout(
        title=f"NEUROSAFE ROBOTICS STUDIO · {replay.signal_name}",
        height=690,
        margin={"l": 0, "r": 0, "t": 65, "b": 20},
        paper_bgcolor="#0b1020",
        font={"color": "#dce5f2", "family": "Inter, Arial, sans-serif"},
        scene={
            "bgcolor": "#0b1020",
            "xaxis": {"title": "X · lateral", "range": [-1.25, 1.25], "color": "#94a3b8", "gridcolor": "#253047"},
            "yaxis": {"title": "Y · reach", "range": [-0.7, 1.0], "color": "#94a3b8", "gridcolor": "#253047"},
            "zaxis": {"title": "Z · height", "range": [0.0, 2.0], "color": "#94a3b8", "gridcolor": "#253047"},
            "aspectmode": "manual",
            "aspectratio": {"x": 1.2, "y": 0.9, "z": 1.1},
            "camera": {"eye": {"x": 2.15, "y": 2.35, "z": 1.55}},
        },
        legend={"orientation": "h", "y": 1.02, "x": 0.02},
        updatemenus=[
            {
                "type": "buttons",
                "direction": "left",
                "x": 0.02,
                "y": 0.0,
                "showactive": False,
                "buttons": [
                    {
                        "label": "▶ Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "fromcurrent": True,
                                "frame": {"duration": frame_duration, "redraw": True},
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "Ⅱ Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "mode": "immediate",
                                "frame": {"duration": 0, "redraw": False},
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "active": 0,
                "x": 0.22,
                "y": 0.0,
                "len": 0.75,
                "currentvalue": {"prefix": "Replay time: "},
                "steps": slider_steps,
            }
        ],
    )
    return figure
