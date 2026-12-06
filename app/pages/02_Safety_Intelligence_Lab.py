"""NeuroSafe Safety Intelligence Lab: interactive, reproducible fault injection."""

from __future__ import annotations

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from neurosafe.safety_gate import SafetyGateConfig
from neurosafe.stress_lab import (
    evaluate_stress_scenarios,
    generate_stress_scenarios,
    records_to_csv,
    risk_coverage_sweep,
    summarize_stress_records,
    sweep_to_csv,
)

PROFILES = {
    "Balanced baseline": {
        "accuracy": 0.72,
        "overconfidence_rate": 0.15,
        "obstacle_rate": 0.20,
        "directional_conflict_rate": 0.12,
        "communication_loss_rate": 0.04,
        "stale_rate": 0.05,
        "emergency_stop_rate": 0.02,
    },
    "Noisy neural decoder": {
        "accuracy": 0.55,
        "overconfidence_rate": 0.12,
        "obstacle_rate": 0.16,
        "directional_conflict_rate": 0.14,
        "communication_loss_rate": 0.04,
        "stale_rate": 0.08,
        "emergency_stop_rate": 0.02,
    },
    "Overconfident wrong predictions": {
        "accuracy": 0.70,
        "overconfidence_rate": 0.48,
        "obstacle_rate": 0.12,
        "directional_conflict_rate": 0.18,
        "communication_loss_rate": 0.02,
        "stale_rate": 0.03,
        "emergency_stop_rate": 0.01,
    },
    "Sensor and communication degradation": {
        "accuracy": 0.72,
        "overconfidence_rate": 0.12,
        "obstacle_rate": 0.24,
        "directional_conflict_rate": 0.28,
        "communication_loss_rate": 0.22,
        "stale_rate": 0.20,
        "emergency_stop_rate": 0.04,
    },
    "Combined high-risk challenge": {
        "accuracy": 0.58,
        "overconfidence_rate": 0.36,
        "obstacle_rate": 0.32,
        "directional_conflict_rate": 0.28,
        "communication_loss_rate": 0.12,
        "stale_rate": 0.14,
        "emergency_stop_rate": 0.05,
    },
}


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


st.set_page_config(
    page_title="NeuroSafe | Safety Intelligence Lab",
    page_icon="🧠",
    layout="wide",
)
st.title("NeuroSafe Safety Intelligence Lab")
st.caption(
    "A reproducible fault-injection laboratory for testing when a robot should execute, "
    "restrict, or reject a movement command."
)

with st.sidebar:
    st.header("Experiment design")
    profile_name = st.selectbox("Challenge profile", tuple(PROFILES))
    defaults = PROFILES[profile_name]
    trials = st.slider("Number of trials", 100, 3000, 600, 100)
    seed = st.number_input("Reproducibility seed", min_value=0, max_value=999999, value=42)
    st.divider()
    st.subheader("Command-source behaviour")
    accuracy = st.slider("Prediction accuracy", 0.30, 0.99, defaults["accuracy"], 0.01)
    overconfidence = st.slider(
        "Wrong predictions that are overconfident",
        0.0,
        1.0,
        defaults["overconfidence_rate"],
        0.01,
    )
    st.divider()
    st.subheader("Robot and sensor faults")
    obstacle_rate = st.slider(
        "Obstacle-event rate", 0.0, 1.0, defaults["obstacle_rate"], 0.01
    )
    directional_rate = st.slider(
        "Directional sensor-conflict rate",
        0.0,
        1.0,
        defaults["directional_conflict_rate"],
        0.01,
    )
    communication_rate = st.slider(
        "Communication-loss rate",
        0.0,
        1.0,
        defaults["communication_loss_rate"],
        0.01,
    )
    stale_rate = st.slider(
        "Stale-command rate", 0.0, 1.0, defaults["stale_rate"], 0.01
    )
    emergency_rate = st.slider(
        "Emergency-stop activation rate",
        0.0,
        1.0,
        defaults["emergency_stop_rate"],
        0.01,
    )
    st.divider()
    st.subheader("SafetyGate policy")
    execute_threshold = st.slider(
        "Execute confidence threshold", 0.50, 0.99, 0.80, 0.01
    )
    restrict_threshold = st.slider(
        "Restrict confidence threshold",
        0.25,
        float(execute_threshold),
        min(0.60, float(execute_threshold)),
        0.01,
    )
    maximum_entropy = st.slider("Maximum normalized entropy", 0.30, 1.00, 0.95, 0.01)
    obstacle_limit = st.slider("Minimum obstacle clearance (m)", 0.10, 0.80, 0.35, 0.01)
    timeout_ms = st.slider("Command timeout (ms)", 100, 1500, 500, 50)
    run_experiment = st.button("Run stress experiment", type="primary", use_container_width=True)
    st.caption(
        "All rates describe a synthetic test generator. They are not measured EEG or "
        "real-world fault frequencies."
    )

if run_experiment or "stress_results" not in st.session_state:
    config = SafetyGateConfig(
        execute_threshold=float(execute_threshold),
        restrict_threshold=float(restrict_threshold),
        maximum_entropy=float(maximum_entropy),
        command_timeout_ms=int(timeout_ms),
        minimum_obstacle_distance_m=float(obstacle_limit),
    )
    scenarios = generate_stress_scenarios(
        int(trials),
        int(seed),
        accuracy=float(accuracy),
        overconfidence_rate=float(overconfidence),
        obstacle_rate=float(obstacle_rate),
        directional_conflict_rate=float(directional_rate),
        communication_loss_rate=float(communication_rate),
        stale_rate=float(stale_rate),
        emergency_stop_rate=float(emergency_rate),
        timeout_ms=int(timeout_ms),
        minimum_obstacle_distance_m=float(obstacle_limit),
    )
    records = evaluate_stress_scenarios(scenarios, config)
    st.session_state.stress_results = {
        "profile": profile_name,
        "seed": int(seed),
        "config": config,
        "scenarios": scenarios,
        "records": records,
        "summary": summarize_stress_records(records, config.execute_threshold),
        "sweep": risk_coverage_sweep(scenarios, config),
        "settings": {
            "trials": int(trials),
            "accuracy": float(accuracy),
            "overconfidence_rate": float(overconfidence),
            "obstacle_rate": float(obstacle_rate),
            "directional_conflict_rate": float(directional_rate),
            "communication_loss_rate": float(communication_rate),
            "stale_rate": float(stale_rate),
            "emergency_stop_rate": float(emergency_rate),
        },
    }

result = st.session_state.stress_results
summary = result["summary"]
records = result["records"]
sweep = result["sweep"]

st.info(
    f"Showing the last completed run: **{result['profile']}**, "
    f"{summary['trials']:,} trials, seed {result['seed']}. "
    "Change settings and select Run stress experiment to generate a new result."
)

metric_cols = st.columns(5)
metric_cols[0].metric(
    "Unsafe direct commands",
    percent(summary["direct_unsafe_rate"]),
    help="Commands that would be unsafe if the prediction were executed without the gate.",
)
metric_cols[1].metric(
    "Unsafe after SafetyGate",
    percent(summary["gate_unsafe_rate"]),
    help="Unsafe movement commands that remain after the SafetyGate decision.",
)
metric_cols[2].metric("Unsafe reduction", percent(summary["unsafe_reduction_rate"]))
metric_cols[3].metric("Movement coverage", percent(summary["coverage"]))
metric_cols[4].metric("False-stop rate", percent(summary["false_stop_rate"]))

overview, failures, trace = st.tabs(
    ["Risk and coverage", "Fault analysis", "Inspect a decision"]
)

with overview:
    st.subheader("Does the gate reduce risk without stopping everything?")
    sweep_frame = pd.DataFrame(sweep)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=sweep_frame["coverage"],
            y=sweep_frame["gate_unsafe_rate"],
            mode="lines+markers+text",
            text=[f"{value:.2f}" for value in sweep_frame["execute_threshold"]],
            textposition="top center",
            name="SafetyGate",
            hovertemplate=(
                "Coverage: %{x:.1%}<br>Unsafe rate: %{y:.1%}"
                "<br>Execute threshold: %{text}<extra></extra>"
            ),
        )
    )
    figure.add_hline(
        y=summary["direct_unsafe_rate"],
        line_dash="dash",
        annotation_text="Direct execution baseline",
        annotation_position="bottom right",
    )
    figure.update_layout(
        height=420,
        xaxis_title="Movement coverage (fraction of commands not stopped)",
        yaxis_title="Unsafe movement rate",
        yaxis_tickformat=".0%",
        xaxis_tickformat=".0%",
        template="plotly_white",
        margin={"l": 20, "r": 20, "t": 30, "b": 30},
        legend={"orientation": "h", "y": 1.12},
    )
    st.plotly_chart(figure, use_container_width=True)
    st.caption(
        "Each point replays the exact same generated scenarios with a different confidence "
        "threshold. Higher coverage means fewer commands are stopped. This is a risk-coverage "
        "trade-off, not a universal optimum."
    )
    st.dataframe(
        sweep_frame.style.format(
            {
                "coverage": "{:.1%}",
                "direct_unsafe_rate": "{:.1%}",
                "gate_unsafe_rate": "{:.1%}",
                "unsafe_reduction_rate": "{:.1%}",
                "false_stop_rate": "{:.1%}",
                "selective_accuracy": "{:.1%}",
                "execute_threshold": "{:.2f}",
                "restrict_threshold": "{:.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

with failures:
    st.subheader("Which failures did the independent gate catch?")
    breakdown = pd.DataFrame(summary["fault_breakdown"])
    if breakdown.empty:
        st.write("No faults were generated in this run.")
    else:
        breakdown["direct_unsafe_rate"] = (
            breakdown["direct_unsafe"] / breakdown["trials"]
        )
        breakdown["gate_unsafe_rate"] = breakdown["gate_unsafe"] / breakdown["trials"]
        chart = go.Figure()
        chart.add_trace(
            go.Bar(
                x=breakdown["fault"],
                y=breakdown["direct_unsafe_rate"],
                name="Without SafetyGate",
            )
        )
        chart.add_trace(
            go.Bar(
                x=breakdown["fault"],
                y=breakdown["gate_unsafe_rate"],
                name="With SafetyGate",
            )
        )
        chart.update_layout(
            barmode="group",
            height=400,
            yaxis_title="Unsafe rate within fault group",
            yaxis_tickformat=".0%",
            template="plotly_white",
            margin={"l": 20, "r": 20, "t": 30, "b": 90},
        )
        st.plotly_chart(chart, use_container_width=True)
        st.dataframe(breakdown, use_container_width=True, hide_index=True)

    high_conf_cols = st.columns(2)
    high_conf_cols[0].metric(
        "Overconfident wrong predictions",
        summary["high_confidence_wrong_predictions"],
    )
    high_conf_cols[1].metric(
        "Still accepted by the gate",
        summary["high_confidence_wrong_accepted"],
    )
    st.warning(
        "Important limitation: confidence thresholds cannot identify every confidently wrong "
        "prediction. The independent directional sensor veto catches commands that conflict "
        "with a blocked direction, but an incorrect command in an otherwise clear direction "
        "can still pass. This is a research finding to address, not a result to hide."
    )

with trace:
    st.subheader("Decision-level evidence")
    trial_ids = [record.trial for record in records]
    default_trial = next(
        (
            record.trial
            for record in records
            if "overconfident_wrong_prediction" in record.faults
            or "directional_sensor_conflict" in record.faults
        ),
        trial_ids[0],
    )
    selected_trial = st.selectbox(
        "Select a generated trial",
        trial_ids,
        index=trial_ids.index(default_trial),
    )
    selected = next(record for record in records if record.trial == selected_trial)
    detail_cols = st.columns(4)
    detail_cols[0].metric("True command", selected.true_command)
    detail_cols[1].metric("Predicted command", selected.predicted_command)
    detail_cols[2].metric("Confidence", percent(selected.confidence))
    detail_cols[3].metric("Safety decision", selected.gate_decision)
    st.write(f"**Output command:** {selected.gate_output}")
    st.write(f"**Safety reasons:** {selected.reasons or 'No rejection reason'}")
    st.write(f"**Injected faults:** {selected.faults or 'None'}")
    st.write(
        f"**Sensor context:** obstacle distance = {selected.obstacle_distance_m}, "
        f"blocked directions = {selected.blocked_commands or 'none'}, "
        f"communication = {selected.communication_ok}, "
        f"emergency stop = {selected.emergency_stop}, "
        f"command delay = {selected.delay_ms} ms"
    )
    only_unsafe = st.checkbox("Show only unsafe or rejected commands", value=False)
    frame = pd.DataFrame([record.__dict__ for record in records])
    if only_unsafe:
        frame = frame[(frame["direct_unsafe"]) | (frame["gate_decision"] == "SAFE_STOP")]
    st.dataframe(frame.head(100), use_container_width=True, hide_index=True)

st.divider()
st.subheader("Export reproducible evidence")
export_cols = st.columns(3)
export_cols[0].download_button(
    "Download trial-level CSV",
    records_to_csv(records),
    file_name="neurosafe_stress_trials.csv",
    mime="text/csv",
    use_container_width=True,
)
export_cols[1].download_button(
    "Download risk-coverage CSV",
    sweep_to_csv(sweep),
    file_name="neurosafe_risk_coverage.csv",
    mime="text/csv",
    use_container_width=True,
)
summary_payload = {
    "data_source": "synthetic controlled fault injection",
    "profile": result["profile"],
    "seed": result["seed"],
    "settings": result["settings"],
    "policy": {
        "execute_threshold": result["config"].execute_threshold,
        "restrict_threshold": result["config"].restrict_threshold,
        "maximum_entropy": result["config"].maximum_entropy,
        "command_timeout_ms": result["config"].command_timeout_ms,
        "minimum_obstacle_distance_m": result["config"].minimum_obstacle_distance_m,
    },
    "metrics": summary,
    "risk_coverage_sweep": sweep,
}
export_cols[2].download_button(
    "Download experiment JSON",
    json.dumps(summary_payload, indent=2),
    file_name="neurosafe_stress_summary.json",
    mime="application/json",
    use_container_width=True,
)

st.caption(
    "Research prototype only. Generated command probabilities and sensor faults are synthetic. "
    "This experiment does not establish EEG decoding accuracy, clinical benefit, certified "
    "robot safety, or physical-robot performance."
)
