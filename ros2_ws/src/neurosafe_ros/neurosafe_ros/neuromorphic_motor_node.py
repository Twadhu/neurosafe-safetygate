from __future__ import annotations

import json
import math
import time
from pathlib import Path

import rclpy
from geometry_msgs.msg import Twist as RosTwist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String

from neurosafe.embodied.checkpoint import build_motor_controller, save_context_memory
from neurosafe.embodied.controller import rate_code_probabilities
from neurosafe.embodied.eeg_closed_loop import RecordedIntent
from neurosafe.embodied.world import RADIUS, Observation, Pose, Twist
from neurosafe.guard import GuardedGate
from neurosafe.models import Command, Prediction, RobotContext
from neurosafe.ros_adapter import (
    LidarFrame,
    actuation_gain_region,
    lidar_point_inflation_for_footprint,
    parse_eeg_prediction_payload,
    parse_lidar_frame,
    pose_from_quaternion,
    project_lidar_obstacles,
)
from neurosafe.safety_gate import SafetyGateConfig
from neurosafe.wheelchair import get_profile


class NeuromorphicMotorNode(Node):
    """Use recorded EEG intent to bias a spiking embodied motor controller in Gazebo."""

    # SDF footprint includes the base and the outer wheel-to-wheel envelope.
    GAZEBO_FOOTPRINT_LENGTH_M = 0.55
    GAZEBO_FOOTPRINT_WIDTH_M = 0.55

    def __init__(self) -> None:
        super().__init__("neurosafe_neuromorphic_motor")
        self.declare_parameter("config_path", "config/default.json")
        self.declare_parameter("goal_x", 4.8)
        self.declare_parameter("goal_y", 0.0)
        self.declare_parameter("control_period_seconds", 0.1)
        self.declare_parameter("low_gain_start_x", 1.2)
        self.declare_parameter("low_gain_end_x", 3.55)
        self.declare_parameter("low_gain_forward_scale", 0.63)
        self.declare_parameter("low_gain_turn_scale", 0.68)
        # "adaptive" keeps the phase-1 controller (default). "contextual" infers the floor from
        # motion instead of the marker and can start from a saved, validated context memory.
        self.declare_parameter("controller_kind", "adaptive")
        self.declare_parameter("context_checkpoint_path", "")
        self.declare_parameter("checkpoint_save_period_seconds", 30.0)
        self.declare_parameter("enable_recovery", False)
        # "" keeps the unchanged robot; "wheelchair" adds the assistive-wheelchair platform
        # profile (slower, gentle acceleration and braking, longer stopping distance).
        self.declare_parameter("profile", "")
        # Opt-in gate guards (defaults add nothing): a temperature fitted on held-out people,
        # k-of-n confirmation of a motion command, and a stream health monitor.
        self.declare_parameter("gate_temperature", 1.0)
        self.declare_parameter("gate_confirm_required", 1)
        self.declare_parameter("gate_confirm_window", 1)
        self.declare_parameter("gate_health_monitor", False)
        self.declare_parameter("gate_health_flip_limit", 4)

        config_path = Path(str(self.get_parameter("config_path").value))
        try:
            config = SafetyGateConfig.from_json(config_path)
        except FileNotFoundError:
            self.get_logger().warning("Config not found; using built-in safe defaults")
            config = SafetyGateConfig()

        self.profile = get_profile(str(self.get_parameter("profile").value))
        self.body_velocity = Twist()
        # The profile can only make the EEG-input gate stricter; its thresholds stay as given.
        self.input_gate = GuardedGate.from_options(
            config if self.profile is None else self.profile.apply_to(config),
            temperature=float(self.get_parameter("gate_temperature").value),
            confirm_required=int(self.get_parameter("gate_confirm_required").value),
            confirm_window=int(self.get_parameter("gate_confirm_window").value),
            health=bool(self.get_parameter("gate_health_monitor").value),
            health_flip_limit=int(self.get_parameter("gate_health_flip_limit").value),
        )
        self.motor, memory_status = build_motor_controller(
            str(self.get_parameter("controller_kind").value),
            config,
            checkpoint=str(self.get_parameter("context_checkpoint_path").value) or None,
            recovery=bool(self.get_parameter("enable_recovery").value),
            profile=self.profile,
        )
        self.checkpoint_path = str(self.get_parameter("context_checkpoint_path").value)
        self.get_logger().info(f"Motor controller: {memory_status}")
        self.goal = (
            float(self.get_parameter("goal_x").value),
            float(self.get_parameter("goal_y").value),
        )
        self.low_gain_start_x = float(self.get_parameter("low_gain_start_x").value)
        self.low_gain_end_x = float(self.get_parameter("low_gain_end_x").value)
        self.low_gain_forward_scale = float(
            self.get_parameter("low_gain_forward_scale").value
        )
        self.low_gain_turn_scale = float(self.get_parameter("low_gain_turn_scale").value)
        # Validate all disturbance settings during startup, not in the control callback.
        actuation_gain_region(
            self.low_gain_start_x,
            self.low_gain_start_x,
            self.low_gain_end_x,
            self.low_gain_forward_scale,
            self.low_gain_turn_scale,
        )
        self.pose: Pose | None = None
        self.lidar_frame: LidarFrame | None = None
        self.odom_received_at: float | None = None
        self.scan_received_at: float | None = None
        self.closest_obstacle: float | None = None
        self.emergency_stop = False
        self.intent = Command.STOP
        self.intent_speed_scale = 0.0
        self.intent_rate_code = 0.0
        self.intent_received_at: float | None = None
        self.latest_prediction: Prediction | None = None
        self.latest_gate_result = None
        self.latest_gate_error = "waiting_for_prediction"

        self.velocity_publisher = self.create_publisher(RosTwist, "/cmd_vel", 10)
        self.status_publisher = self.create_publisher(String, "/neurosafe/status", 10)
        self.create_subscription(
            String, "/neurosafe/eeg_prediction", self.on_prediction, 10
        )
        self.create_subscription(
            Odometry, "/odom", self.on_odom, qos_profile_sensor_data
        )
        self.create_subscription(
            LaserScan, "/scan", self.on_scan, qos_profile_sensor_data
        )
        self.create_subscription(
            Bool, "/neurosafe/emergency_stop", self.on_emergency, 10
        )

        period = float(self.get_parameter("control_period_seconds").value)
        if not math.isfinite(period) or period <= 0:
            raise ValueError("control_period_seconds must be a finite positive number")
        self.timer = self.create_timer(period, self.control_tick)
        save_period = float(self.get_parameter("checkpoint_save_period_seconds").value)
        if hasattr(self.motor, "library") and self.checkpoint_path and save_period > 0:
            self.create_timer(save_period, self.save_memory)
        self.get_logger().info(
            "Neuromorphic motor controller ready; waiting for odometry, lidar and EEG"
        )

    def save_memory(self) -> None:
        """Persist trusted contexts; a failed save must never disturb the control loop."""

        library = getattr(self.motor, "library", None)
        if library is None or not self.checkpoint_path:
            return
        try:
            save_context_memory(library, self.checkpoint_path)
        except OSError as exc:
            self.get_logger().warning(f"Could not save context memory: {exc}")

    def on_odom(self, message: Odometry) -> None:
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        try:
            self.pose = pose_from_quaternion(
                position.x,
                position.y,
                orientation.x,
                orientation.y,
                orientation.z,
                orientation.w,
            )
        except ValueError as exc:
            self.pose = None
            self.odom_received_at = None
            self.latest_gate_error = f"invalid_odometry: {exc}"
            self.get_logger().error(self.latest_gate_error)
            return
        self.odom_received_at = time.monotonic()

    def on_scan(self, message: LaserScan) -> None:
        self.scan_received_at = time.monotonic()
        try:
            self.lidar_frame = parse_lidar_frame(
                message.ranges,
                angle_min=message.angle_min,
                angle_increment=message.angle_increment,
                range_min=message.range_min,
                range_max=message.range_max,
            )
        except ValueError as exc:
            self.lidar_frame = None
            self.closest_obstacle = None
            self.latest_gate_result = None
            self.latest_gate_error = f"invalid_lidar_scan: {exc}"
            self.get_logger().error(self.latest_gate_error)
            return
        self.closest_obstacle = self.lidar_frame.closest_range_m

    def on_emergency(self, message: Bool) -> None:
        self.emergency_stop = bool(message.data)
        if self.emergency_stop:
            self.intent = Command.STOP
            self.intent_speed_scale = 0.0
            self.intent_rate_code = 0.0
            self.publish_stop("emergency_stop_active")

    def on_prediction(self, message: String) -> None:
        try:
            payload = json.loads(message.data)
            prediction = parse_eeg_prediction_payload(payload, now=time.time())
        except (TypeError, ValueError) as exc:
            self.intent = Command.STOP
            self.intent_speed_scale = 0.0
            self.intent_rate_code = 0.0
            self.intent_received_at = time.monotonic()
            self.latest_prediction = None
            self.latest_gate_result = None
            self.latest_gate_error = f"malformed_prediction: {exc}"
            self.get_logger().error(self.latest_gate_error)
            self.publish_stop("malformed_prediction")
            return

        context = RobotContext(
            obstacle_distance_m=self.closest_obstacle,
            emergency_stop=self.emergency_stop,
            now=time.time(),
        )
        result = self.input_gate.evaluate(prediction, context)
        self.latest_prediction = prediction
        self.latest_gate_result = result
        self.latest_gate_error = ""
        self.intent = result.output_command
        self.intent_speed_scale = result.speed_scale
        self.intent_received_at = time.monotonic()

    def obstacles_from_scan(self):
        if self.pose is None or self.lidar_frame is None:
            return ()
        point_inflation = lidar_point_inflation_for_footprint(
            self.GAZEBO_FOOTPRINT_LENGTH_M,
            self.GAZEBO_FOOTPRINT_WIDTH_M,
            RADIUS,
        )
        return project_lidar_obstacles(
            self.lidar_frame,
            self.pose,
            obstacle_radius_m=point_inflation,
        )

    def control_tick(self) -> None:
        now = time.monotonic()
        if (
            self.pose is None
            or self.lidar_frame is None
            or self.odom_received_at is None
            or self.scan_received_at is None
        ):
            if self.lidar_frame is None and self.scan_received_at is not None:
                reason = self.latest_gate_error or "invalid_lidar_scan"
            elif self.pose is None and self.odom_received_at is None and self.latest_gate_error.startswith("invalid_odometry"):
                reason = self.latest_gate_error
            else:
                reason = "waiting_for_robot_sensors"
            self.intent = Command.STOP
            self.intent_speed_scale = 0.0
            self.intent_rate_code = 0.0
            self.latest_gate_result = None
            action = self.motor.step(None, self.goal, now, intent=Command.STOP)
            self.publish_action(action, reason)
            return

        observation_time = min(self.odom_received_at, self.scan_received_at)
        if now - observation_time > 0.31:
            self.intent = Command.STOP
            self.intent_speed_scale = 0.0
            self.intent_rate_code = 0.0
            self.latest_gate_result = None
            action = self.motor.step(None, self.goal, now, intent=Command.STOP)
            self.publish_action(action, "stale_robot_sensors")
            return

        try:
            obstacles = self.obstacles_from_scan()
        except ValueError as exc:
            self.intent = Command.STOP
            self.intent_speed_scale = 0.0
            self.intent_rate_code = 0.0
            self.latest_gate_result = None
            self.latest_gate_error = f"invalid_lidar_geometry: {exc}"
            action = self.motor.step(None, self.goal, now, intent=Command.STOP)
            self.publish_action(action, self.latest_gate_error)
            return

        floor_zone, plant_forward_scale, plant_turn_scale = actuation_gain_region(
            self.pose.x,
            self.low_gain_start_x,
            self.low_gain_end_x,
            self.low_gain_forward_scale,
            self.low_gain_turn_scale,
        )
        observation = Observation(
            timestamp=observation_time,
            pose=self.pose,
            obstacles=obstacles,
            emergency_stop=self.emergency_stop,
            floor_zone=floor_zone,
        )

        timeout = self.input_gate.config.command_timeout_ms / 1000.0
        if self.emergency_stop:
            intent, speed_scale = Command.STOP, 0.0
            self.latest_gate_result = None
            self.latest_gate_error = "emergency_stop_active"
        elif self.intent_received_at is None:
            intent, speed_scale = Command.STOP, 0.0
            self.latest_gate_result = None
            self.latest_gate_error = "waiting_for_prediction"
        elif now - self.intent_received_at > timeout:
            intent, speed_scale = Command.STOP, 0.0
            self.latest_gate_result = None
            self.latest_gate_error = "prediction_watchdog_timeout"
        else:
            intent, speed_scale = self.intent, self.intent_speed_scale

        self.intent = intent
        self.intent_speed_scale = speed_scale
        self.intent_rate_code = 0.0
        if self.latest_prediction is not None and intent in (Command.LEFT, Command.RIGHT):
            rate_code = rate_code_probabilities(self.latest_prediction.probabilities)
            self.intent_rate_code = (
                float(rate_code[intent.value]["event_count"]) / 12.0
            )
        action = self.motor.step(
            observation,
            self.goal,
            now,
            intent=intent,
            input_speed_scale=speed_scale,
            intent_confidence=self.intent_rate_code,
        )
        self.publish_action(
            action,
            plant_forward_scale=plant_forward_scale,
            plant_turn_scale=plant_turn_scale,
        )

    def neural_activity_payload(self, action=None) -> dict[str, object]:
        """Expose EEG rate coding and the selector's actual software neuron state."""

        prediction = self.latest_prediction
        probabilities = (
            dict(prediction.probabilities) if prediction is not None else {}
        )
        serialised_probabilities = {
            getattr(label, "value", str(label)): float(value)
            for label, value in probabilities.items()
        }
        network = self.motor.network
        plasticity = network.plasticity.diagnostics()
        candidate_scores = (
            dict(action.scores)
            if action is not None and action.scores
            else dict(network.last_input_scores)
        )
        spike_age = (
            max(0.0, time.monotonic() - network.last_spike_time)
            if network.last_spike_time is not None
            else None
        )
        return {
            "encoding_source": "recorded_eeg_classifier_probabilities",
            "input_command": prediction.command.value if prediction is not None else "WAITING",
            "gated_intent": self.intent.value,
            "eeg_gate_decision": (
                self.latest_gate_result.decision.value
                if self.latest_gate_result is not None else "SAFE_STOP"
            ),
            "input_probabilities": serialised_probabilities,
            "input_rate_code": rate_code_probabilities(probabilities),
            "gated_intent_rate": self.intent_rate_code,
            "candidate_scores": candidate_scores,
            "weighted_candidate_scores": dict(network.last_weighted_scores),
            "synaptic_weights": plasticity["weights"],
            "eligibility_traces": plasticity["eligibility"],
            "last_motor_reward": plasticity["last_reward"],
            "plasticity_updates": plasticity["update_count"],
            "plasticity_positive_updates": plasticity["positive_update_count"],
            "plasticity_negative_updates": plasticity["negative_update_count"],
            "plasticity_last_updated_skills": plasticity["last_updated_skills"],
            "encoded_candidate_levels": dict(network.encoded),
            "membrane_potentials": dict(network.potential),
            "fired_neurons": list(network.last_fired),
            "last_input_events": list(network.last_events),
            "selected_neuron": network.selected,
            "plasticity_enabled": network.plasticity_enabled,
            "network_update_age_s": (
                max(0.0, time.monotonic() - network.last_update_time)
                if network.last_update_time is not None
                else None
            ),
            "last_spike_age_s": spike_age,
            "network_totals": {
                "events": network.events,
                "spikes": network.spikes,
                "updates": network.updates,
            },
        }

    def operator_need(self) -> str:
        """Which way the planned route needs the operator to steer (for guided EEG replay)."""

        if self.pose is None:
            return "UNKNOWN"
        route = getattr(self.motor, "route", ())
        return RecordedIntent.need(self.pose, route, self.goal).value

    def publish_action(
        self,
        action,
        reason_override: str = "",
        *,
        plant_forward_scale: float = 1.0,
        plant_turn_scale: float = 1.0,
    ) -> None:
        motion = action.motion
        if self.profile is not None:
            # Enforce the same acceleration and braking limits the controller plans with, so
            # the chair never starts or stops harder than the occupant is meant to feel.
            self.body_velocity = self.profile.dynamics.slew(self.body_velocity, motion)
            motion = self.body_velocity
        velocity = RosTwist()
        velocity.linear.x = float(motion.forward * plant_forward_scale)
        velocity.angular.z = float(motion.turn * plant_turn_scale)
        self.velocity_publisher.publish(velocity)

        gate = self.latest_gate_result
        feedback = self.motor.feedback
        status = String()
        status.data = json.dumps(
            {
                "operator_need": self.operator_need(),
                "requested_command": (
                    self.latest_prediction.command.value
                    if self.latest_prediction is not None
                    else "UNKNOWN"
                ),
                "gated_intent": self.intent.value,
                "eeg_gate_decision": (
                    gate.decision.value if gate is not None else "SAFE_STOP"
                ),
                "eeg_gate_reasons": (
                    list(gate.reasons)
                    if gate is not None
                    else [self.latest_gate_error or reason_override or "no_prediction"]
                ),
                "motor_skill": action.skill,
                "motor_decision": action.decision.value,
                "motor_reason": reason_override or action.reason,
                "motion_gate_decision": action.decision.value,
                "motion_gate_reason": action.reason,
                "swept_clearance_m": action.clearance_m,
                "neural_activity": self.neural_activity_payload(action),
                "platform_profile": self.profile.name if self.profile is not None else "none",
                "linear_x_mps": velocity.linear.x,
                "angular_z_radps": velocity.angular.z,
                "input_speed_scale": self.intent_speed_scale,
                "plant_forward_scale": plant_forward_scale,
                "plant_turn_scale": plant_turn_scale,
                "body_zone": self.motor.zone,
                "closest_obstacle_m": self.closest_obstacle,
                "lidar_valid_beams": (
                    self.lidar_frame.valid_beams if self.lidar_frame is not None else 0
                ),
                "lidar_total_beams": (
                    self.lidar_frame.total_beams if self.lidar_frame is not None else 0
                ),
                "lidar_valid_fraction": (
                    self.lidar_frame.valid_beams / self.lidar_frame.total_beams
                    if self.lidar_frame is not None else 0.0
                ),
                "scan_age_s": (
                    round(time.monotonic() - self.scan_received_at, 4)
                    if self.scan_received_at is not None else None
                ),
                "odometry_age_s": (
                    round(time.monotonic() - self.odom_received_at, 4)
                    if self.odom_received_at is not None else None
                ),
                "eeg_age_s": (
                    round(time.monotonic() - self.intent_received_at, 4)
                    if self.intent_received_at is not None else None
                ),
                "eeg_confidence": gate.confidence if gate is not None else None,
                "eeg_entropy": gate.entropy if gate is not None else None,
                "spiking_updates": self.motor.network.updates,
                "spiking_events": self.motor.network.events,
                "spikes": self.motor.network.spikes,
                "plasticity_updates": self.motor.network.plasticity.update_count,
                "last_motor_reward": self.motor.network.plasticity.last_reward,
                "body_model_updates": self.motor.model.updates,
                "body_forward_gain": self.motor.model.forward,
                "body_turn_gain": self.motor.model.turn,
                "body_predicted_forward_mps": (
                    feedback.predicted_forward if feedback is not None else None
                ),
                "body_measured_forward_mps": (
                    feedback.measured_forward if feedback is not None else None
                ),
                "body_predicted_turn_radps": (
                    feedback.predicted_turn if feedback is not None else None
                ),
                "body_measured_turn_radps": (
                    feedback.measured_turn if feedback is not None else None
                ),
            }
        )
        self.status_publisher.publish(status)

    def publish_stop(self, reason: str) -> None:
        self.intent_rate_code = 0.0
        self.body_velocity = Twist()
        self.velocity_publisher.publish(RosTwist())
        status = String()
        status.data = json.dumps(
            {
                "gated_intent": Command.STOP.value,
                "eeg_gate_decision": "SAFE_STOP",
                "motor_decision": "SAFE_STOP",
                "motor_reason": reason,
                "motion_gate_decision": "SAFE_STOP",
                "motion_gate_reason": reason,
                "swept_clearance_m": None,
                "body_zone": self.motor.zone,
                "body_model_updates": self.motor.model.updates,
                "body_forward_gain": self.motor.model.forward,
                "body_turn_gain": self.motor.model.turn,
                "spiking_updates": self.motor.network.updates,
                "spiking_events": self.motor.network.events,
                "spikes": self.motor.network.spikes,
                "plasticity_updates": self.motor.network.plasticity.update_count,
                "last_motor_reward": self.motor.network.plasticity.last_reward,
                "eeg_gate_reasons": [reason],
                "neural_activity": self.neural_activity_payload(),
                "linear_x_mps": 0.0,
                "angular_z_radps": 0.0,
                "reasons": [reason],
            }
        )
        self.status_publisher.publish(status)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NeuromorphicMotorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_stop("node_shutdown")
        node.save_memory()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
