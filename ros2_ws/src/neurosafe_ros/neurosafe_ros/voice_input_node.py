"""Publish offline voice intent as ChannelReading JSON; simulated mode is the default."""

from __future__ import annotations

import json
import math
from pathlib import Path
from time import time
from typing import Any

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from neurosafe.intent_channels import ChannelReading
from neurosafe.models import Command
from neurosafe.voice_input import (
    SimulatedSpeechRecognizer,
    VoskSpeechRecognizer,
    safe_voice_reading,
)

TOPIC = "/neurosafe/channels/voice"


class VoiceInputNode(Node):
    """Acquire voice intent without ever publishing motor commands.

    ``mode=simulated`` is deterministic and has no audio dependencies.  ``mode=real`` is an
    explicit opt-in to local Vosk/sounddevice capture.  Initialization, acquisition, validation,
    and serialization errors all result in invalid STOP readings, never the last motion command.
    """

    def __init__(self) -> None:
        super().__init__("neurosafe_voice_input")
        self.publisher = self.create_publisher(String, TOPIC, 10)
        self._sequence = -1
        self._closed = False
        self.recognizer = None
        self._initialisation_error = ""

        self.declare_parameter("config_path", "config/voice.json")
        config_path = Path(str(self.get_parameter("config_path").value))
        try:
            with config_path.open(encoding="utf-8") as handle:
                config = json.load(handle)
            if not isinstance(config, dict):
                raise TypeError("voice config must be a JSON object")
        except FileNotFoundError:
            config = {}
            self.get_logger().warning("Voice config not found; using simulated safe defaults")
        except (OSError, TypeError, ValueError) as exc:
            config = {}
            self._initialisation_error = f"config_error:{type(exc).__name__}"
            self.get_logger().error(f"Invalid voice config; voice input is unavailable: {exc}")

        def parameter(name: str, fallback: Any, *, use_config: bool = True) -> Any:
            default = config.get(name, fallback) if use_config else fallback
            self.declare_parameter(name, default)
            return self.get_parameter(name).value

        self.mode = str(parameter("mode", "simulated")).strip().lower()
        # A ROS mode override must not label real audio with the simulation file's provenance.
        mode_matches_config = str(config.get("mode", "simulated")).strip().lower() == self.mode
        default_source = "simulated-voice" if self.mode == "simulated" else "vosk-local"
        self.source_id = str(
            parameter("source_id", default_source, use_config=mode_matches_config)
        ).strip()
        if not self.source_id:
            self.source_id = "voice"
            self._initialisation_error = "invalid_source_id"
        default_calibration = "simulated-v1" if self.mode == "simulated" else ""
        self.calibration_id = (
            str(
                parameter("calibration_id", default_calibration, use_config=mode_matches_config)
            ).strip()
            or None
        )

        raw_period = parameter("period_seconds", 0.5)
        try:
            period = float(raw_period)
            if not math.isfinite(period) or period <= 0:
                raise ValueError
        except (TypeError, ValueError):
            period = 0.5
            self._initialisation_error = "invalid_period_seconds"
            self.get_logger().error(
                "period_seconds must be finite and positive; using safe fallback"
            )

        common = {
            "source_id": self.source_id,
            "calibration_id": self.calibration_id,
            "minimum_confidence": parameter("minimum_confidence", 0.70),
            "maximum_noise_level": parameter("maximum_noise_level", 0.70),
            "minimum_quality": parameter("minimum_quality", 0.25),
        }
        try:
            if self._initialisation_error:
                raise RuntimeError(self._initialisation_error)
            if self.mode == "simulated":
                script_json = str(parameter("script_json", json.dumps(config.get("script", []))))
                script = json.loads(script_json)
                if not isinstance(script, list):
                    raise TypeError("script_json must contain a JSON list")
                self.recognizer = SimulatedSpeechRecognizer(script, **common)
            elif self.mode == "real":
                device = str(parameter("device", "")).strip() or None
                self.recognizer = VoskSpeechRecognizer(
                    str(parameter("model_path", "")),
                    sample_rate=parameter("sample_rate", 16000),
                    record_seconds=parameter("record_seconds", 4.0),
                    end_silence_seconds=parameter("end_silence_seconds", 0.65),
                    frame_duration_ms=parameter("frame_duration_ms", 40),
                    speech_rms_threshold=parameter("speech_rms_threshold", 0.008),
                    device=device,
                    **common,
                )
            else:
                raise ValueError("mode must be 'simulated' or explicitly 'real'")
        except Exception as exc:  # noqa: BLE001 - all optional-backend errors must fail closed
            self.recognizer = None
            self._initialisation_error = f"initialisation_error:{type(exc).__name__}"
            self.get_logger().error(f"Voice recognizer unavailable; publishing safe STOP: {exc}")

        self.timer = self.create_timer(period, self.publish_next)
        self.get_logger().info(f"Voice input mode={self.mode}; topic={TOPIC}")

    def _next_safe_reading(
        self, reason: str, *, metadata: dict[str, object] | None = None
    ) -> ChannelReading:
        self._sequence += 1
        return safe_voice_reading(
            reason,
            sequence=self._sequence,
            created_at=time(),
            source_id=self.source_id,
            calibration_id=self.calibration_id,
            metadata=metadata,
        )

    def _publish(self, reading: ChannelReading) -> None:
        message = String()
        message.data = reading.to_json()
        self.publisher.publish(message)

    def publish_failure(self, reason: str) -> None:
        """Best-effort safe fallback; even a publisher failure cannot emit a motion command."""

        try:
            self._publish(self._next_safe_reading(reason))
        except Exception as exc:  # noqa: BLE001 - ROS publishers may raise backend-specific errors
            self.get_logger().error(f"Could not publish voice safe STOP: {exc}")

    def publish_next(self) -> None:
        try:
            if self.recognizer is None:
                reading = self._next_safe_reading(
                    self._initialisation_error or "recognizer_unavailable"
                )
            else:
                reading = self.recognizer.recognize()
                if not isinstance(reading, ChannelReading) or reading.channel != "voice":
                    raise TypeError("recognizer returned a non-voice ChannelReading")
                if reading.sequence <= self._sequence:
                    raise ValueError("recognizer returned a non-increasing sequence")
                self._sequence = reading.sequence
                if not reading.valid and any(
                    command is not Command.STOP and float(probability) != 0.0
                    for command, probability in reading.probabilities.items()
                ):
                    raise ValueError("invalid voice reading contained motion probability")
            self._publish(reading)
        except Exception as exc:  # noqa: BLE001 - timer callback is the final safety boundary
            self.get_logger().error(f"Voice input failed closed: {exc}")
            self.publish_failure(f"runtime_error:{type(exc).__name__}")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.recognizer is not None:
            try:
                self.recognizer.close()
            except Exception as exc:  # noqa: BLE001 - cleanup errors must not restart intent output
                self.get_logger().error(f"Voice recognizer close failed: {exc}")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = VoiceInputNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        if node is None:
            rclpy.shutdown()
            raise
        node.get_logger().error(f"Voice node failed closed: {exc}")
        node.publish_failure(f"node_error:{type(exc).__name__}")
    finally:
        if node is not None:
            node.publish_failure("node_shutdown")
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
