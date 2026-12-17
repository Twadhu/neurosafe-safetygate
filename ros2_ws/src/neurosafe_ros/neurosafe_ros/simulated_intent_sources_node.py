"""ROS 2 transport for deterministic simulated EEG, voice, and silent-speech readings."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from neurosafe.intent_channels import CHANNEL_NAMES, ChannelReading
from neurosafe.simulated_intent_sources import SimulatedIntentSources

TOPICS = {channel: f"/neurosafe/channels/{channel}" for channel in CHANNEL_NAMES}


class SimulatedIntentSourcesNode(Node):
    """Publish intent evidence only; never publish ``Twist`` or another actuator command.

    A dropped channel is not published for that timer tick.  Finite completion and shutdown both
    send one explicit STOP reading per channel before the timer is cancelled.  STOP sequences stay
    monotonic across scenario loops and dropouts so the fusion admission guard can accept them.
    """

    def __init__(self) -> None:
        super().__init__("neurosafe_simulated_intent_sources")
        self._closed = False
        self._stop_published = False

        self.declare_parameter("config_path", "config/simulated_sources.json")
        config_path = Path(str(self.get_parameter("config_path").value))
        config: dict[str, object] = {}
        if str(config_path):
            try:
                loaded = json.loads(config_path.read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise TypeError("simulated-sources config must be a JSON object")
                config = loaded
            except FileNotFoundError:
                self.get_logger().warning(
                    "Simulated-sources config not found; using clean agreement defaults"
                )

        def parameter(name: str, fallback: object):
            self.declare_parameter(name, config.get(name, fallback))
            return self.get_parameter(name).value

        scenario = parameter("scenario", "agreement")
        seed = parameter("seed", 0)
        loop = parameter("loop", False)
        period = parameter("period_seconds", 0.5)
        if isinstance(period, bool):
            raise TypeError("period_seconds must be a finite positive number")
        self.period_seconds = float(period)
        if not math.isfinite(self.period_seconds) or self.period_seconds <= 0.0:
            raise ValueError("period_seconds must be a finite positive number")

        self.sources = SimulatedIntentSources(str(scenario), seed=seed, loop=loop)
        # ``publishers`` is a read-only rclpy Node property; keep transport handles private.
        self._channel_publishers = {
            channel: self.create_publisher(String, TOPICS[channel], 10)
            for channel in CHANNEL_NAMES
        }
        self.timer = self.create_timer(self.period_seconds, self.publish_next)
        self.get_logger().info(
            f"Simulated intent scenario={self.sources.scenario} seed={self.sources.seed} "
            f"period={self.period_seconds:.3f}s loop={self.sources.loop}"
        )

    def _publish(self, reading: ChannelReading, *, expected_channel: str) -> None:
        if not isinstance(reading, ChannelReading) or reading.channel != expected_channel:
            raise TypeError(f"expected a {expected_channel} ChannelReading")
        message = String()
        message.data = reading.to_json()
        self._channel_publishers[expected_channel].publish(message)

    def publish_next(self) -> None:
        if self._closed:
            return
        try:
            readings = self.sources.next_readings(time.time())
        except Exception as exc:  # noqa: BLE001 - timer callback is the final safety boundary
            self.get_logger().error(f"Simulated intent source failed closed: {exc}")
            self.publish_stop(f"source_error:{type(exc).__name__}")
            return
        if not readings:
            self.publish_stop("end_of_scenario")
            return

        failed = False
        for channel in CHANNEL_NAMES:
            reading = readings[channel]
            if reading is None:
                continue
            try:
                self._publish(reading, expected_channel=channel)
            except Exception as exc:  # noqa: BLE001 - isolate channel transport failures
                failed = True
                self.get_logger().error(f"Could not publish simulated {channel} reading: {exc}")
        if failed:
            self.publish_stop("transport_error")

    def publish_stop(self, reason: str = "end_of_scenario") -> None:
        """Best-effort explicit STOP on every topic; repeated calls are harmless."""

        if self._stop_published:
            return
        self._stop_published = True
        self._closed = True
        try:
            readings = self.sources.stop_readings(time.time(), reason=reason)
        except Exception as exc:  # noqa: BLE001 - defensive; no fallback may contain motion
            self.get_logger().error(f"Could not construct simulated STOP readings: {exc}")
            self.timer.cancel()
            return
        for channel in CHANNEL_NAMES:
            reading = readings[channel]
            assert reading is not None  # stop_readings never drops a channel
            try:
                self._publish(reading, expected_channel=channel)
            except Exception as exc:  # noqa: BLE001 - still attempt the remaining STOP topics
                self.get_logger().error(f"Could not publish simulated {channel} STOP: {exc}")
        self.timer.cancel()
        self.get_logger().info(f"Published explicit STOP on all intent channels: {reason}")

    def close(self) -> None:
        self.publish_stop("node_shutdown")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = SimulatedIntentSourcesNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
