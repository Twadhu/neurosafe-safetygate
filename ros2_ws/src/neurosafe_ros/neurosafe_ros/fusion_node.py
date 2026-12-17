from __future__ import annotations

import json
import time
from math import isfinite

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String

from neurosafe.fusion_runtime import FusionConfig, FusionResult, FusionRuntime
from neurosafe.intent_channels import CHANNEL_NAMES, ChannelReading, prediction_payload
from neurosafe.learning_manager import LearningManager
from neurosafe.learning_messages import (
    parse_reviewed_channel_feedback,
    parse_reviewed_mission_outcome,
)
from neurosafe.models import Command, Prediction


class FusionNode(Node):
    """ROS 2 transport adapter for the simulation-safe ``FusionRuntime``."""

    def __init__(self) -> None:
        super().__init__("neurosafe_fusion")
        self.declare_parameter("min_quality", FusionConfig.min_quality)
        self.declare_parameter("max_age_s", FusionConfig.max_age_s)
        self.declare_parameter("future_tolerance_s", FusionConfig.future_tolerance_s)
        self.declare_parameter("seed", 0)
        self.declare_parameter("learning_checkpoint_path", "")
        self.declare_parameter("batch_window_seconds", 0.05)
        batch_window = float(self.get_parameter("batch_window_seconds").value)
        if not isfinite(batch_window) or batch_window <= 0.0:
            raise ValueError("batch_window_seconds must be finite and positive")
        config = FusionConfig(
            min_quality=float(self.get_parameter("min_quality").value),
            max_age_s=float(self.get_parameter("max_age_s").value),
            future_tolerance_s=float(self.get_parameter("future_tolerance_s").value),
        )
        self.runtime = FusionRuntime(
            config=config,
            seed=int(self.get_parameter("seed").value),
        )
        learning_path = str(self.get_parameter("learning_checkpoint_path").value).strip()
        self.learning_manager = LearningManager(learning_path) if learning_path else None
        self.learning_status = (
            "disabled" if self.learning_manager is None else "cold: no accepted checkpoint"
        )
        self.learning_fault = False
        self.learning_fault_reason = "learning_rollback_failed"
        self._batch_pending = False
        self._last_output_command: Command | None = None
        self._last_output_decision_id: int | None = None
        if self.learning_manager is not None:
            restored = self.learning_manager.restore(reliability=self.runtime.brain.learner)
            self.learning_status = restored.status
            self.get_logger().info(f"Bounded channel learning memory: {restored.status}")
        self.prediction_publisher = self.create_publisher(String, "/neurosafe/fused_prediction", 10)
        self.status_publisher = self.create_publisher(String, "/neurosafe/fusion_status", 10)
        for channel in CHANNEL_NAMES:
            self.create_subscription(
                String,
                f"/neurosafe/channels/{channel}",
                lambda message, name=channel: self.on_channel(name, message),
                10,
            )
        self.create_subscription(
            String,
            "/neurosafe/learning/channel_feedback",
            self.on_channel_feedback,
            10,
        )
        if self.learning_manager is not None:
            self.create_subscription(
                String,
                "/neurosafe/learning/mission_outcome",
                self.on_learning_outcome,
                10,
            )
            self.create_subscription(
                Bool, "/neurosafe/learning/rollback", self.on_learning_rollback, 10
            )
        self.batch_timer = self.create_timer(batch_window, self.flush)

    def on_channel(self, channel: str, message: String) -> None:
        now = time.time()
        try:
            reading = ChannelReading.from_json(message.data)
            if reading.channel != channel:
                raise ValueError(
                    f"channel payload {reading.channel!r} arrived on {channel!r} topic"
                )
            result = self.runtime.ingest(
                reading,
                now=now,
                received_monotonic=time.monotonic(),
                advance=False,
            )
        except (TypeError, ValueError) as exc:
            self.get_logger().warning(f"Rejected {channel} channel reading: {exc}")
            self._publish_status(
                {
                    "status": "rejected",
                    "accepted": False,
                    "channel": channel,
                    "reason": "malformed_reading",
                    "error": str(exc),
                    "sources": [],
                    "channel_quality": {},
                }
            )
            return

        self._batch_pending = self._batch_pending or result.accepted
        self._publish_result(result)

    def flush(self) -> None:
        """Publish at most one decision for all readings accepted in this batch window."""

        if not self._batch_pending:
            return
        self._batch_pending = False
        if self.learning_fault:
            self._publish_stop(self.learning_fault_reason)
            return
        try:
            result = self.runtime.decide(
                now=time.time(), received_monotonic=time.monotonic()
            )
        except (TypeError, ValueError, AttributeError) as exc:
            self.learning_fault = True
            self.learning_fault_reason = "fusion_decision_failed"
            self.learning_status = f"fusion decision failed closed: {exc}"
            self.get_logger().error(self.learning_status)
            self._publish_stop("fusion_decision_failed")
            return
        self._publish_result(result)
        if result.diagnostics.get("stream_override") == "conflict":
            if self._last_output_command not in (None, Command.STOP):
                self._publish_stop("conflict_revocation", result=result)
            return
        if result.prediction is not None:
            self._publish_prediction(result)

    def _publish_prediction(self, result: FusionResult) -> None:
        assert result.prediction is not None
        decision_id = int(result.diagnostics["decision_id"])
        payload = prediction_payload(
            result.prediction,
            sources=result.sources,
            channel_quality=result.channel_quality,
        )
        payload["status"] = result.status
        payload["decision_id"] = decision_id
        self._publish_prediction_payload(payload)
        self._last_output_command = result.prediction.command
        self._last_output_decision_id = decision_id

    def _publish_stop(self, reason: str, *, result: FusionResult | None = None) -> None:
        """Emit an unequivocal STOP that revokes an earlier asynchronous motion decision."""

        revoked = self._last_output_decision_id
        now = time.time()
        prediction = Prediction(
            Command.STOP,
            {command: float(command is Command.STOP) for command in Command},
            now,
        )
        payload = prediction_payload(
            prediction,
            sources=(),
            channel_quality={} if result is None else result.channel_quality,
        )
        payload["status"] = reason
        if revoked is not None:
            payload["revokes_decision_id"] = revoked
        self._publish_prediction_payload(payload)
        self._last_output_command = Command.STOP
        self._last_output_decision_id = None
        self.runtime.invalidate_decision()

    def _publish_prediction_payload(self, payload: dict[str, object]) -> None:
        output = String()
        output.data = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        self.prediction_publisher.publish(output)

    def on_channel_feedback(self, message: String) -> None:
        """Apply at most one reviewed confirm/undo to the identified decision."""

        try:
            payload = json.loads(message.data)
            decision_id, reward = parse_reviewed_channel_feedback(payload)
            result = self.runtime.apply_feedback(reward, decision_id=decision_id)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            self.learning_status = f"rejected: invalid channel feedback ({exc})"
            self.get_logger().warning(self.learning_status)
            self._publish_status(
                {
                    "status": "channel_feedback",
                    "accepted": False,
                    "reason": "malformed_feedback",
                    "error": str(exc),
                    "sources": [],
                    "channel_quality": {},
                }
            )
            return
        self._publish_status(
            {
                "status": "channel_feedback",
                "accepted": result["applied"],
                "sources": [],
                "channel_quality": {},
                "feedback": result,
            }
        )

    def on_learning_outcome(self, message: String) -> None:
        """Persist channel gains only after a separately reviewed safe mission."""

        if self.learning_manager is None:
            return
        try:
            payload = json.loads(message.data)
            outcome = parse_reviewed_mission_outcome(payload)
            result = self.learning_manager.commit(
                outcome, reliability=self.runtime.brain.learner
            )
            self.learning_status = result.reason
            self.get_logger().info(f"Channel learning commit: {result.reason}")
        except (TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            self.learning_status = f"rejected: invalid reviewed outcome ({exc})"
            self.get_logger().error(self.learning_status)
        self._publish_status(
            {
                "status": "channel_learning_commit",
                "accepted": self.learning_status.startswith("accepted revision"),
                "sources": [],
                "channel_quality": {},
            }
        )

    def on_learning_rollback(self, message: Bool) -> None:
        if self.learning_manager is None or not bool(message.data):
            return
        try:
            restored = self.learning_manager.rollback(
                reliability=self.runtime.brain.learner
            )
            self.learning_status = restored.status
            self.runtime.invalidate_decision()
            self.learning_fault = not restored.restored
            if restored.restored:
                self.get_logger().info(f"Channel learning rollback: {restored.status}")
            else:
                self.learning_fault_reason = "learning_rollback_unavailable"
                self._publish_stop(self.learning_fault_reason)
                self.get_logger().warning(f"Channel learning rollback unavailable: {restored.status}")
        except (TypeError, ValueError, OSError) as exc:
            self.learning_status = f"rollback failed closed: {exc}"
            self.learning_fault = True
            self.learning_fault_reason = "learning_rollback_failed"
            self.runtime.invalidate_decision()
            self._publish_stop("learning_rollback_failed")
            self.get_logger().error(self.learning_status)
        self._publish_status(
            {
                "status": "channel_learning_rollback",
                "accepted": self.learning_status.startswith("warm:"),
                "sources": [],
                "channel_quality": {},
            }
        )

    def _publish_result(self, result: FusionResult) -> None:
        self._publish_status(
            {
                "status": result.status,
                "sources": list(result.sources),
                "channel_quality": dict(result.channel_quality),
                "diagnostics": dict(result.diagnostics),
                "command": (
                    result.prediction.command.value if result.prediction is not None else None
                ),
            }
        )

    def _publish_status(self, payload: dict[str, object]) -> None:
        learner = self.runtime.brain.learner
        message = String()
        message.data = json.dumps(
            {
                **payload,
                "learning_memory_enabled": self.learning_manager is not None,
                "learning_memory_status": self.learning_status,
                "learning_fault": self.learning_fault,
                "batch_pending": self._batch_pending,
                "channel_learning_updates": learner.updates,
                "channel_gains": dict(learner.gains),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        self.status_publisher.publish(message)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_stop("node_shutdown")
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
