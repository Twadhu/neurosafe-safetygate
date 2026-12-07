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

from neurosafe.embodied.controller import MotorController
from neurosafe.embodied.world import Observation, Pose
from neurosafe.models import Command, Prediction, RobotContext
from neurosafe.robot_simulator import CircleObstacle
from neurosafe.safety_gate import SafetyGate, SafetyGateConfig


class NeuromorphicMotorNode(Node):
    """Use recorded EEG intent to bias a spiking embodied motor controller in Gazebo."""

    def __init__(self) -> None:
        super().__init__("neurosafe_neuromorphic_motor")
        self.declare_parameter("config_path", "config/default.json")
        self.declare_parameter("goal_x", 4.8)
        self.declare_parameter("goal_y", 0.0)
        self.declare_parameter("control_period_seconds", 0.1)

        config_path = Path(str(self.get_parameter("config_path").value))
        try:
            config = SafetyGateConfig.from_json(config_path)
        except FileNotFoundError:
            self.get_logger().warning("Config not found; using built-in safe defaults")
            config = SafetyGateConfig()

        self.input_gate = SafetyGate(config)
        self.motor = MotorController("adaptive-spiking", gate_config=config)
        self.goal = (
            float(self.get_parameter("goal_x").value),
            float(self.get_parameter("goal_y").value),
        )
        self.pose: Pose | None = None
        self.scan: LaserScan | None = None
        self.odom_received_at: float | None = None
        self.scan_received_at: float | None = None
        self.closest_obstacle: float | None = None
        self.scan_valid = False
        self.emergency_stop = False
        self.intent = Command.STOP
        self.intent_speed_scale = 0.0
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
        self.get_logger().info(
            "Neuromorphic motor controller ready; waiting for odometry, lidar and EEG"
        )

    def on_odom(self, message: Odometry) -> None:
        position = message.pose.pose.position
        orientation = message.pose.pose.orientation
        values = (
            position.x,
            position.y,
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
        )
        norm = math.sqrt(
            orientation.x**2
            + orientation.y**2
            + orientation.z**2
            + orientation.w**2
        )
        if not all(math.isfinite(value) for value in values) or norm < 1e-6:
            self.pose = None
            self.odom_received_at = None
            return

        qx = orientation.x / norm
        qy = orientation.y / norm
        qz = orientation.z / norm
        qw = orientation.w / norm
        sin_yaw = 2.0 * (qw * qz + qx * qy)
        cos_yaw = 1.0 - 2.0 * (qy * qy + qz * qz)
        self.pose = Pose(float(position.x), float(position.y), math.atan2(sin_yaw, cos_yaw))
        self.odom_received_at = time.monotonic()

    def on_scan(self, message: LaserScan) -> None:
        self.scan = message
        self.scan_received_at = time.monotonic()
        metadata = (
            message.range_min,
            message.range_max,
            message.angle_min,
            message.angle_increment,
        )
        if (
            not all(math.isfinite(value) for value in metadata)
            or not message.ranges
            or message.range_min < 0
            or message.range_max <= message.range_min
        ):
            self.scan_valid = False
            self.closest_obstacle = None
            return

        self.scan_valid = True
        valid = [
            float(distance)
            for distance in message.ranges
            if math.isfinite(distance)
            and message.range_min <= distance <= message.range_max
        ]
        self.closest_obstacle = min(valid) if valid else float(message.range_max)

    def on_emergency(self, message: Bool) -> None:
        self.emergency_stop = bool(message.data)
        if self.emergency_stop:
            self.intent = Command.STOP
            self.intent_speed_scale = 0.0
            self.publish_stop("emergency_stop_active")

    def on_prediction(self, message: String) -> None:
        try:
            payload = json.loads(message.data)
            probabilities = {
                Command(name): float(value)
                for name, value in payload["probabilities"].items()
            }
            created_at = float(payload["created_at"])
            if not math.isfinite(created_at) or created_at > time.time() + 0.05:
                raise ValueError("prediction timestamp is invalid or in the future")
            prediction = Prediction(
                command=Command(payload["command"]),
                probabilities=probabilities,
                created_at=created_at,
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self.intent = Command.STOP
            self.intent_speed_scale = 0.0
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

    def obstacles_from_scan(self) -> tuple[CircleObstacle, ...]:
        if self.pose is None or self.scan is None:
            return ()

        scan = self.scan
        pose = self.pose
        sensor_x = pose.x + 0.28 * math.cos(pose.heading)
        sensor_y = pose.y + 0.28 * math.sin(pose.heading)
        maximum_distance = min(float(scan.range_max), 3.0)
        stride = max(1, len(scan.ranges) // 30)
        obstacles: dict[tuple[int, int], CircleObstacle] = {}

        for index in range(0, len(scan.ranges), stride):
            distance = float(scan.ranges[index])
            if (
                not math.isfinite(distance)
                or distance < max(float(scan.range_min), 0.10)
                or distance >= maximum_distance
            ):
                continue
            angle = pose.heading + float(scan.angle_min) + index * float(
                scan.angle_increment
            )
            x = sensor_x + distance * math.cos(angle)
            y = sensor_y + distance * math.sin(angle)
            key = (round(x * 10), round(y * 10))
            obstacles[key] = CircleObstacle(key[0] / 10, key[1] / 10, 0.12)

        return tuple(obstacles[key] for key in sorted(obstacles))

    def control_tick(self) -> None:
        now = time.monotonic()
        if (
            self.pose is None
            or self.scan is None
            or not self.scan_valid
            or self.odom_received_at is None
            or self.scan_received_at is None
        ):
            action = self.motor.step(None, self.goal, now, intent=Command.STOP)
            self.publish_action(action, "waiting_for_robot_sensors")
            return

        observation_time = min(self.odom_received_at, self.scan_received_at)
        if now - observation_time > 0.31:
            action = self.motor.step(None, self.goal, now, intent=Command.STOP)
            self.publish_action(action, "stale_robot_sensors")
            return

        observation = Observation(
            timestamp=observation_time,
            pose=self.pose,
            obstacles=self.obstacles_from_scan(),
            emergency_stop=self.emergency_stop,
            floor_zone="base",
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
        action = self.motor.step(
            observation,
            self.goal,
            now,
            intent=intent,
            input_speed_scale=speed_scale,
        )
        self.publish_action(action)

    def publish_action(self, action, reason_override: str = "") -> None:
        velocity = RosTwist()
        velocity.linear.x = float(action.motion.forward)
        velocity.angular.z = float(action.motion.turn)
        self.velocity_publisher.publish(velocity)

        gate = self.latest_gate_result
        status = String()
        status.data = json.dumps(
            {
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
                "linear_x_mps": velocity.linear.x,
                "angular_z_radps": velocity.angular.z,
                "input_speed_scale": self.intent_speed_scale,
                "closest_obstacle_m": self.closest_obstacle,
                "spiking_updates": self.motor.network.updates,
                "spikes": self.motor.network.spikes,
                "body_forward_gain": self.motor.model.forward,
                "body_turn_gain": self.motor.model.turn,
            }
        )
        self.status_publisher.publish(status)

    def publish_stop(self, reason: str) -> None:
        self.velocity_publisher.publish(RosTwist())
        status = String()
        status.data = json.dumps(
            {
                "gated_intent": Command.STOP.value,
                "eeg_gate_decision": "SAFE_STOP",
                "motor_decision": "SAFE_STOP",
                "motor_reason": reason,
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
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
