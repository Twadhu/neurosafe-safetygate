from __future__ import annotations

import json
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String

from neurosafe.models import RobotContext
from neurosafe.ros_adapter import (
    parse_eeg_prediction_payload,
    parse_lidar_frame,
    shared_control_velocity,
)
from neurosafe.safety_gate import SafetyGate, SafetyGateConfig


class SafetyGateNode(Node):
    """Apply SafetyGate to EEG predictions and publish safe robot velocity."""

    SCAN_STALE_S = 0.5  # a scan older than this is treated as no scan at all

    def __init__(self) -> None:
        super().__init__("neurosafe_safety_gate")
        self.declare_parameter("config_path", "config/default.json")
        config_path = str(self.get_parameter("config_path").value)
        try:
            config = SafetyGateConfig.from_json(config_path)
        except FileNotFoundError:
            self.get_logger().warning("Config not found; using built-in safe defaults")
            config = SafetyGateConfig()
        self.gate = SafetyGate(config)
        self.closest_obstacle: float | None = None
        self.scan_received_at: float | None = None
        self.rear_obstacle: float | None = None
        self.rear_received_at: float | None = None
        self.emergency_stop = False
        self.last_prediction_monotonic: float | None = None
        self.watchdog_stopped = False
        self.velocity_publisher = self.create_publisher(Twist, "/cmd_vel", 10)
        self.status_publisher = self.create_publisher(String, "/neurosafe/status", 10)
        self.create_subscription(String, "/neurosafe/eeg_prediction", self.on_prediction, 10)
        self.create_subscription(LaserScan, "/scan", self.on_scan, qos_profile_sensor_data)
        self.create_subscription(
            LaserScan, "/scan_rear", self.on_rear_scan, qos_profile_sensor_data
        )
        self.create_subscription(Bool, "/neurosafe/emergency_stop", self.on_emergency, 10)
        self.create_timer(0.1, self.watchdog)

    @staticmethod
    def closest_from(message: LaserScan) -> float | None:
        """Closest valid return, or None when the scan is corrupt (too few valid beams)."""

        try:
            return parse_lidar_frame(
                message.ranges,
                angle_min=message.angle_min,
                angle_increment=message.angle_increment,
                range_min=message.range_min,
                range_max=message.range_max,
            ).closest_range_m
        except ValueError:
            return None

    def on_scan(self, message: LaserScan) -> None:
        self.closest_obstacle = self.closest_from(message)
        self.scan_received_at = time.monotonic()

    def on_rear_scan(self, message: LaserScan) -> None:
        self.rear_obstacle = self.closest_from(message)
        self.rear_received_at = time.monotonic()

    def fresh(self, value: float | None, received_at: float | None) -> float | None:
        """``value`` only while its scan is recent; a stalled lidar must not look like a clear one."""

        if value is None or received_at is None:
            return None
        return value if time.monotonic() - received_at <= self.SCAN_STALE_S else None

    def on_emergency(self, message: Bool) -> None:
        self.emergency_stop = bool(message.data)
        if self.emergency_stop:
            self.publish_stop("emergency_stop_active")

    def on_prediction(self, message: String) -> None:
        try:
            prediction = parse_eeg_prediction_payload(json.loads(message.data), now=time.time())
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self.get_logger().error(f"Rejected malformed prediction: {exc}")
            self.publish_stop("malformed_prediction")
            return

        self.last_prediction_monotonic = time.monotonic()
        self.watchdog_stopped = False
        closest = self.fresh(self.closest_obstacle, self.scan_received_at)
        if closest is None:
            self.publish_stop("lidar_unavailable")
            return

        result = self.gate.evaluate(
            prediction,
            RobotContext(
                obstacle_distance_m=closest,
                emergency_stop=self.emergency_stop,
                rear_obstacle_distance_m=self.fresh(self.rear_obstacle, self.rear_received_at),
            ),
        )
        velocity = shared_control_velocity(
            result.output_command,
            result.speed_scale,
            closest,
            normal_speed_mps=self.gate.config.normal_speed_mps,
            minimum_obstacle_distance_m=self.gate.config.minimum_obstacle_distance_m,
        )
        twist = Twist()
        twist.linear.x = velocity.linear_x
        twist.angular.z = velocity.angular_z
        self.velocity_publisher.publish(twist)
        status = String()
        status.data = json.dumps(
            {
                "requested_command": result.requested_command.value,
                "output_command": result.output_command.value,
                "decision": result.decision.value,
                "confidence": result.confidence,
                "entropy": result.entropy,
                "speed_scale": result.speed_scale,
                "closest_obstacle_m": closest,
                "rear_clearance_m": self.fresh(self.rear_obstacle, self.rear_received_at),
                "reasons": list(result.reasons),
            }
        )
        self.status_publisher.publish(status)

    def watchdog(self) -> None:
        if self.last_prediction_monotonic is None:
            if not self.watchdog_stopped:
                self.publish_stop("waiting_for_prediction")
                self.watchdog_stopped = True
            return
        timeout_seconds = self.gate.config.command_timeout_ms / 1000
        if (
            time.monotonic() - self.last_prediction_monotonic > timeout_seconds
            and not self.watchdog_stopped
        ):
            self.publish_stop("prediction_watchdog_timeout")
            self.watchdog_stopped = True

    def publish_stop(self, reason: str = "safe_stop") -> None:
        self.velocity_publisher.publish(Twist())
        status = String()
        status.data = json.dumps(
            {
                "requested_command": "UNKNOWN",
                "output_command": "STOP",
                "decision": "SAFE_STOP",
                "closest_obstacle_m": self.closest_obstacle,
                "reasons": [reason],
            }
        )
        self.status_publisher.publish(status)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SafetyGateNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_stop("node_shutdown")
        node.destroy_node()
        rclpy.shutdown()
