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
    body_velocity_from_poses,
    controller_speed_scale,
    fresh_value,
    lidar_point_inflation_for_footprint,
    merge_obstacles,
    parse_channel_readings,
    parse_eeg_prediction_payload,
    parse_lidar_frame,
    pose_from_quaternion,
    project_lidar_obstacles,
    steering_intent,
)
from neurosafe.safety_gate import SafetyGateConfig
from neurosafe.spiking_brain import StreamingBrain
from neurosafe.terrain import (
    GroundSensor,
    HazardMemory,
    TerrainCourse,
    TerrainEstimator,
    TerrainPlant,
    TerrainPolicy,
)
from neurosafe.wheelchair import get_profile


class NeuromorphicMotorNode(Node):
    """Use recorded EEG intent to bias a spiking embodied motor controller in Gazebo."""

    # SDF footprint includes the base and the outer wheel-to-wheel envelope.
    GAZEBO_FOOTPRINT_LENGTH_M = 0.55
    GAZEBO_FOOTPRINT_WIDTH_M = 0.55
    # The rear lidar sits behind the base and faces backwards (see the SDF world).
    REAR_SENSOR_OFFSET_M = 0.285
    REAR_STALE_S = 0.5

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
        # Multichannel mode: intent comes from the spiking fusion brain (EEG, voice, silent
        # speech) on /neurosafe/channel_readings instead of one EEG prediction per message.
        self.declare_parameter("fusion_enabled", False)
        self.declare_parameter("fusion_channels", "eeg,voice,throat")
        self.declare_parameter("fusion_seed", 0)
        self.declare_parameter("fusion_decision_rate_hz", 29.0)
        # "" keeps the unchanged floor model; a course JSON turns on terrain handling.
        self.declare_parameter("terrain_course_path", "")
        self.declare_parameter("terrain_seed", 0)
        self.declare_parameter("terrain_sensor_miss_rate", 0.0)
        # False keeps the surface effects but removes every defence (no estimator, no caps, no
        # ground sensor): the terrain-blind chair that the aware one is compared with.
        self.declare_parameter("terrain_aware", True)

        config_path = Path(str(self.get_parameter("config_path").value))
        try:
            config = SafetyGateConfig.from_json(config_path)
        except FileNotFoundError:
            self.get_logger().warning("Config not found; using built-in safe defaults")
            config = SafetyGateConfig()

        self.profile = get_profile(str(self.get_parameter("profile").value))
        self.body_velocity = Twist()
        # The profile can only make the EEG-input gate stricter; its thresholds stay as given.
        self.fusion = bool(self.get_parameter("fusion_enabled").value)
        self.input_gate = GuardedGate.from_options(
            config if self.profile is None else self.profile.apply_to(config),
            temperature=float(self.get_parameter("gate_temperature").value),
            confirm_required=int(self.get_parameter("gate_confirm_required").value),
            confirm_window=int(self.get_parameter("gate_confirm_window").value),
            health=bool(self.get_parameter("gate_health_monitor").value),
            health_flip_limit=int(self.get_parameter("gate_health_flip_limit").value),
            channel_policy=self.fusion,
        )
        # The live brain may use no evidence older than the gate can execute.
        self.channel_max_age_s = self.input_gate.config.command_timeout_ms / 1000.0
        self.brain: StreamingBrain | None = None
        self.fusion_channels: tuple[str, ...] = ()
        self.latest_sources: tuple[str, ...] = ()
        self.latest_heard_sources: tuple[str, ...] = ()
        self.rejected_channels: tuple[str, ...] = ()
        self.last_channel_stamp = float("-inf")
        if self.fusion:
            names = tuple(
                part.strip()
                for part in str(self.get_parameter("fusion_channels").value).split(",")
                if part.strip()
            )
            if not names or any(name not in ("eeg", "voice", "throat") for name in names):
                raise ValueError("fusion_channels must list eeg, voice and/or throat")
            from neurosafe.spiking_brain import BrainConfig

            self.fusion_channels = names
            self.brain = StreamingBrain(
                names,
                BrainConfig(decision_rate_hz=float(
                    self.get_parameter("fusion_decision_rate_hz").value)),
                seed=int(self.get_parameter("fusion_seed").value),
                max_evidence_age_s=self.channel_max_age_s,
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
        self.course: TerrainCourse | None = None
        self.terrain_aware = bool(self.get_parameter("terrain_aware").value)
        course_path = str(self.get_parameter("terrain_course_path").value)
        if course_path:
            self.course = TerrainCourse.load(course_path)
            dynamics = self.profile.dynamics if self.profile is not None else None
            brake = dynamics.brake if dynamics is not None and dynamics.brake else 0.5
            self.terrain_plant = TerrainPlant(brake, int(self.get_parameter("terrain_seed").value))
            self.terrain_estimator = TerrainEstimator(0.1)
            self.terrain_policy = TerrainPolicy(brake_mps2=brake)
            self.hazard_memory = HazardMemory()
            self.ground_sensor = GroundSensor(
                self.course,
                # A pothole has its real size already; the planner's buffer adds the safety distance.
                inflation_m=0.0,
                miss_rate=float(self.get_parameter("terrain_sensor_miss_rate").value),
                seed=int(self.get_parameter("terrain_seed").value),
            )
            self.terrain_zone = "base"
            self.terrain_feature: str | None = None
        self._previous_motion = Twist()
        self._previous_pose: tuple[Pose, float] | None = None
        self.terrain_belief = None
        self.terrain_limits = None
        self.pose: Pose | None = None
        self.lidar_frame: LidarFrame | None = None
        self.rear_frame: LidarFrame | None = None
        self.rear_received_at: float | None = None
        self.rear_obstacle: float | None = None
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
            LaserScan, "/scan_rear", self.on_rear_scan, qos_profile_sensor_data
        )
        if self.fusion:
            self.create_subscription(
                String, "/neurosafe/channel_readings", self.on_channel_readings, 10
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

    def on_rear_scan(self, message: LaserScan) -> None:
        """Rear lidar: gives the clearance behind the chair that a BACK command needs."""

        try:
            self.rear_frame = parse_lidar_frame(
                message.ranges,
                angle_min=message.angle_min,
                angle_increment=message.angle_increment,
                range_min=message.range_min,
                range_max=message.range_max,
            )
        except ValueError as exc:
            # A corrupt rear scan must read as "unknown", which refuses BACK, never as "clear".
            self.rear_frame = None
            self.rear_obstacle = None
            self.rear_received_at = None
            self.get_logger().error(f"invalid_rear_scan: {exc}")
            return
        self.rear_received_at = time.monotonic()
        self.rear_obstacle = self.rear_frame.closest_range_m

    def rear_clearance(self) -> float | None:
        """Distance to the closest thing behind the chair, or None if it is not known now."""

        return fresh_value(
            self.rear_obstacle, self.rear_received_at, time.monotonic(), self.REAR_STALE_S
        )

    def reject_channel_frame(self, reason: str) -> None:
        """Fail closed when a channel frame is malformed, stale, replayed or empty."""

        self.latest_gate_error = reason
        self.get_logger().error(reason)
        self.intent = Command.STOP
        self.intent_speed_scale = 0.0
        self.intent_rate_code = 0.0
        self.intent_received_at = time.monotonic()
        self.latest_prediction = None
        self.latest_gate_result = None
        self.latest_sources = ()
        self.latest_heard_sources = ()
        if self.brain is not None:
            self.brain.reset()
        self.publish_stop(reason)

    def on_channel_readings(self, message: String) -> None:
        """Feed one multichannel frame to the spiking brain; a decision goes through the gate."""

        assert self.brain is not None
        now = time.time()
        try:
            payload = json.loads(message.data)
            readings, rejected, created_at = parse_channel_readings(
                payload, now=now, max_age_s=self.channel_max_age_s
            )
        except (TypeError, ValueError) as exc:
            self.reject_channel_frame(f"malformed_channel_message: {exc}")
            return
        if created_at <= self.last_channel_stamp:
            self.reject_channel_frame("channel_message_not_newer")
            return
        self.last_channel_stamp = created_at
        self.rejected_channels = rejected
        usable = {
            name: readings[name] for name in self.fusion_channels if name in readings
        }
        if not usable:
            # An empty frame must not reuse old buffered evidence or leave old motion active.
            self.reject_channel_frame("no_valid_channel_readings")
            return
        self.latest_gate_error = ""
        prediction = self.brain.push(usable, now, observed_at=created_at)
        if prediction is None:
            return  # insufficient fresh evidence: the existing command expires via the watchdog
        self.latest_sources = tuple(sorted(self.brain.last_agreeing_sources))
        self.latest_heard_sources = tuple(sorted(self.brain.last_sources))
        self.apply_prediction(prediction, self.latest_sources)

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

        self.apply_prediction(prediction, None)

    def apply_prediction(self, prediction: Prediction, sources) -> None:
        """Run one decoded intent through the SafetyGate (with its sources, if known)."""

        context = RobotContext(
            obstacle_distance_m=self.closest_obstacle,
            emergency_stop=self.emergency_stop,
            now=time.time(),
            rear_obstacle_distance_m=self.rear_clearance(),
        )
        result = self.input_gate.evaluate(prediction, context, sources)
        self.latest_prediction = prediction
        self.latest_gate_result = result
        self.latest_gate_error = ""
        self.intent = result.output_command
        self.intent_speed_scale = controller_speed_scale(
            result, self.input_gate.config.restricted_speed_scale
        )
        self.intent_received_at = time.monotonic()

    def obstacles_from_scan(self):
        if self.pose is None or self.lidar_frame is None:
            return ()
        point_inflation = lidar_point_inflation_for_footprint(
            self.GAZEBO_FOOTPRINT_LENGTH_M,
            self.GAZEBO_FOOTPRINT_WIDTH_M,
            RADIUS,
        )
        front = project_lidar_obstacles(
            self.lidar_frame,
            self.pose,
            obstacle_radius_m=point_inflation,
        )
        groups = [front]
        if self.rear_clearance() is not None and self.rear_frame is not None:
            groups.append(
                project_lidar_obstacles(
                    self.rear_frame,
                    self.pose,
                    sensor_offset_m=self.REAR_SENSOR_OFFSET_M,
                    sensor_yaw_rad=math.pi,
                    obstacle_radius_m=point_inflation,
                )
            )
        if self.course is not None and self.terrain_aware:
            # Potholes are invisible to the lidar; the ground sensor reports them as obstacles.
            groups.append(self.hazard_memory.update(
                self.pose, self.ground_sensor.potholes_ahead(self.pose)))
        return merge_obstacles(*groups)

    def measured_motion(self) -> Twist | None:
        """Body velocity from two consecutive odometry poses (None until there are two)."""

        if self.pose is None or self.odom_received_at is None:
            return None
        previous, self._previous_pose = self._previous_pose, (self.pose, self.odom_received_at)
        if previous is None:
            return None
        before, before_time = previous
        return body_velocity_from_poses(before, self.pose, self.odom_received_at - before_time)

    def update_terrain(self) -> tuple[str, float, float]:
        """Estimate the ground from motion, set the controller's limits, return the floor label.

        Returns (floor_zone, plant_forward_scale, plant_turn_scale). Terrain mode drives the plant
        model itself in ``publish_action``, so the two scales are 1.0 here.
        """

        measured = self.measured_motion()
        if not self.terrain_aware:
            return "base", 1.0, 1.0
        if measured is not None:
            self.terrain_belief = self.terrain_estimator.update(self._previous_motion, measured)
        belief = self.terrain_belief or self.terrain_estimator.belief()
        bump = self.ground_sensor.bump_distance(self.pose)
        self.terrain_limits = self.terrain_policy.limits(belief, bump)
        self.motor.set_terrain_limits(
            self.terrain_limits.speed_cap_mps, self.terrain_limits.extra_margin_m
        )
        if belief.evidence >= self.terrain_estimator.min_evidence and belief.confidence >= 0.6:
            self.terrain_zone = belief.best
        return self.terrain_zone, 1.0, 1.0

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

        if self.course is not None:
            floor_zone, plant_forward_scale, plant_turn_scale = self.update_terrain()
        else:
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
        if intent == Command.BACK:
            # The gate checked the space behind when the command arrived; check it again every
            # tick, because the chair keeps moving and the rear scan can go stale or fail.
            rear = self.rear_clearance()
            if rear is None:
                intent, speed_scale = Command.STOP, 0.0
                self.latest_gate_result = None
                self.latest_gate_error = "rear_clearance_unknown"
            elif rear < self.input_gate.config.minimum_rear_distance_m:
                intent, speed_scale = Command.STOP, 0.0
                self.latest_gate_result = None
                self.latest_gate_error = "rear_obstacle_too_close"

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

    def fusion_payload(self) -> dict[str, object] | None:
        """What the spiking fusion brain heard and decided (None outside fusion mode)."""

        if self.brain is None:
            return None
        result = self.brain.last_result
        payload: dict[str, object] = {
            "channels": list(self.fusion_channels),
            "sources_of_last_decision": list(self.latest_sources),
            "sources_agreeing": list(self.latest_sources),
            "sources_heard": list(self.latest_heard_sources),
            "rejected_channels": list(self.rejected_channels),
        }
        if result is not None:
            payload.update(
                {
                    "rates_hz": {
                        command.value: float(rate)
                        for command, rate in zip(result.commands, result.rates_hz[0], strict=True)
                    },
                    "decision": result.command(0).value,
                    "decision_time_s": (
                        None if math.isnan(result.time_s[0]) else float(result.time_s[0])
                    ),
                    "excitatory_spikes": int(result.spikes[0]),
                }
            )
        return payload

    def terrain_payload(self) -> dict[str, object] | None:
        if self.course is None:
            return None
        belief = self.terrain_belief
        limits = self.terrain_limits
        return {
            "true_surface": (
                self.course.surface_at(self.pose.x, self.pose.y) if self.pose else None
            ),
            "estimated_surface": belief.best if belief is not None else None,
            "estimate_probabilities": dict(belief.probabilities) if belief is not None else {},
            "estimate_evidence": belief.evidence if belief is not None else 0.0,
            "controller_zone": self.terrain_zone,
            "feature_under_chair": self.terrain_feature,
            "speed_cap_mps": limits.speed_cap_mps if limits is not None else None,
            "extra_margin_m": limits.extra_margin_m if limits is not None else 0.0,
            "limit_reason": limits.reason if limits is not None else "",
        }

    def operator_need(self) -> str:
        """Which way the planned route needs the operator to steer (for guided EEG replay)."""

        if self.pose is None:
            return "UNKNOWN"
        route = getattr(self.motor, "route", ())
        return RecordedIntent.need(self.pose, route, self.goal).value

    def operator_intent(self) -> str:
        """FORWARD when already on course, else LEFT / RIGHT (for the guided channel hub)."""

        if self.pose is None:
            return "UNKNOWN"
        route = getattr(self.motor, "route", ())
        return steering_intent(self.pose, route, self.goal).value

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
        self._previous_motion = Twist(float(motion.forward), float(motion.turn))
        velocity = RosTwist()
        if self.course is not None and self.pose is not None:
            # The surface under the chair decides how the body follows the command. This is a
            # simulated floor effect injected here, not a change to Gazebo's wheel friction.
            surface = self.course.surface_at(self.pose.x, self.pose.y)
            feature = self.course.feature_at(self.pose.x, self.pose.y)
            self.terrain_feature = feature
            actual = self.terrain_plant.step(surface, motion, 0.1, feature)
            velocity.linear.x = float(actual.forward)
            velocity.angular.z = float(actual.turn)
        else:
            velocity.linear.x = float(motion.forward * plant_forward_scale)
            velocity.angular.z = float(motion.turn * plant_turn_scale)
        self.velocity_publisher.publish(velocity)

        gate = self.latest_gate_result
        feedback = self.motor.feedback
        status = String()
        status.data = json.dumps(
            {
                "operator_need": self.operator_need(),
                "operator_intent": self.operator_intent(),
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
                "rear_clearance_m": self.rear_clearance(),
                "fusion": self.fusion_payload(),
                "terrain": self.terrain_payload(),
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
        self._previous_motion = Twist()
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
