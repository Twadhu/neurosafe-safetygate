from __future__ import annotations

import json
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from neurosafe.ros_adapter import GuidedReplay, build_eeg_prediction_payload, load_replay_rows


class EEGReplayNode(Node):
    """Replay held-out PhysioNet probabilities as timestamped ROS 2 messages."""

    def __init__(self) -> None:
        super().__init__("neurosafe_eeg_replay")
        self.declare_parameter("predictions_csv", "")
        self.declare_parameter("held_out_subject", 1)
        self.declare_parameter("period_seconds", 2.0)
        self.declare_parameter("loop_replay", False)
        self.declare_parameter("guided", False)
        self.declare_parameter("seed", 0)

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

        self.guided = bool(self.get_parameter("guided").value)
        self.need = "UNKNOWN"
        if self.guided:
            # Operator model of the 2D closed-loop study: the person imagines the movement the
            # planned route needs, and one recorded trial of that cue is replayed per period.
            self.guide = GuidedReplay(self.rows, int(self.get_parameter("seed").value))
            self.create_subscription(String, "/neurosafe/status", self.on_status, 10)

        self.publisher = self.create_publisher(String, "/neurosafe/eeg_prediction", 10)
        self.timer = self.create_timer(period, self.publish_next)
        self.get_logger().info(
            f"Loaded {len(self.rows)} recorded EEG predictions for participant {subject}; "
            f"loop={self.loop_replay}"
        )

    def on_status(self, message: String) -> None:
        try:
            need = json.loads(message.data).get("operator_need", "UNKNOWN")
        except (TypeError, ValueError, AttributeError):
            return
        self.need = need if need in ("LEFT", "RIGHT") else "UNKNOWN"

    def next_guided_row(self) -> dict[str, str]:
        """Replay a recorded trial of the cue the route needs (REST until the route is known)."""

        return self.guide.next_row(self.need)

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
        if self.guided:
            self.publish_row(self.next_guided_row())
            return
        if self.index >= len(self.rows):
            if self.loop_replay:
                self.index = 0
            else:
                self.publish_end_of_replay()
                self.timer.cancel()
                return

        self.publish_row(self.rows[self.index])
        self.index += 1

    def publish_row(self, row: dict[str, str]) -> None:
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
            f"need={self.need} "
            f"truth={payload.get('truth', 'unknown')} "
            f"command={payload['command']} confidence={confidence:.3f}"
        )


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
