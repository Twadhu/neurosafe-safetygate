from __future__ import annotations

import json
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from neurosafe.ros_adapter import build_eeg_prediction_payload, load_replay_rows


class EEGReplayNode(Node):
    """Replay held-out PhysioNet probabilities as timestamped ROS 2 messages."""

    def __init__(self) -> None:
        super().__init__("neurosafe_eeg_replay")
        self.declare_parameter("predictions_csv", "")
        self.declare_parameter("held_out_subject", 1)
        self.declare_parameter("period_seconds", 2.0)
        self.declare_parameter("loop_replay", False)

        path = Path(str(self.get_parameter("predictions_csv").value))
        subject = int(self.get_parameter("held_out_subject").value)
        if not path.is_file():
            raise FileNotFoundError(f"Prediction CSV not found: {path}")

        self.rows = load_replay_rows(path, subject)
        self.index = 0
        self.loop_replay = bool(self.get_parameter("loop_replay").value)
        period = float(self.get_parameter("period_seconds").value)
        if not math.isfinite(period) or period <= 0:
            raise ValueError("period_seconds must be a finite positive number")

        self.publisher = self.create_publisher(String, "/neurosafe/eeg_prediction", 10)
        self.timer = self.create_timer(period, self.publish_next)
        self.get_logger().info(
            f"Loaded {len(self.rows)} recorded EEG predictions for participant {subject}; "
            f"loop={self.loop_replay}"
        )

    def publish_payload(self, payload: dict[str, object]) -> None:
        message = String()
        message.data = json.dumps(payload)
        self.publisher.publish(message)

    def publish_end_of_replay(self, reason: str = "end_of_replay") -> None:
        """Send an explicit STOP before ending, rather than leaving the last turn active."""
        self.publish_payload(
            {
                "truth": reason,
                "command": "STOP",
                "probabilities": {"STOP": 1.0},
                "created_at": time.time(),
            }
        )
        self.get_logger().info("Published STOP; recorded EEG replay has ended")

    def publish_next(self) -> None:
        if self.index >= len(self.rows):
            if self.loop_replay:
                self.index = 0
            else:
                self.publish_end_of_replay()
                self.timer.cancel()
                return

        row = self.rows[self.index]
        try:
            payload = build_eeg_prediction_payload(row, created_at=time.time())
        except ValueError as exc:
            self.get_logger().error(f"Rejected invalid EEG replay row: {exc}")
            self.publish_end_of_replay("invalid_replay_row")
            self.timer.cancel()
            return

        self.publish_payload(payload)
        confidence = max(payload["probabilities"].values())
        self.get_logger().info(
            f"participant={payload.get('participant', 'unknown')} "
            f"trial={payload.get('trial', self.index + 1)} "
            f"truth={payload.get('truth', 'unknown')} "
            f"command={payload['command']} confidence={confidence:.3f}"
        )
        self.index += 1


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EEGReplayNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_end_of_replay("node_shutdown")
        node.destroy_node()
        rclpy.shutdown()
