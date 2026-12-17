"""ROS 2 input adapter for the optional, fail-closed silent-speech EMG channel."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from neurosafe.intent_channels import ChannelReading
from neurosafe.silent_speech import (
    EMGFrame,
    FeatureThresholdSilentSpeechDecoder,
    SerialEMGSource,
    SilentSpeechDecoder,
    SimulatedEMGSource,
    SimulatedSilentSpeechDecoder,
    invalid_silent_speech_reading,
)

TOPIC = "/neurosafe/channels/silent_speech"


class SilentSpeechInputNode(Node):
    """Publish timestamped channel readings; simulation is the only default source.

    Real serial acquisition requires both ``mode:=real`` and
    ``real_hardware_enabled:=true``.  Real decoding always uses the personal feature-threshold
    baseline, never a simulation cue.  Missing calibration, bad contact, timeouts, and all other
    acquisition/decoder errors publish invalid STOP rather than a previous motion command.
    """

    def __init__(self) -> None:
        super().__init__("neurosafe_silent_speech_input")
        self.declare_parameter("config_path", "config/silent_speech.json")
        config_path = str(self.get_parameter("config_path").value)
        config: dict[str, object] = {}
        if config_path:
            try:
                loaded = json.loads(Path(config_path).read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise TypeError("silent-speech config must be a JSON object")
                config = loaded
            except FileNotFoundError:
                self.get_logger().warning(
                    "Silent-speech config not found; using simulated safe defaults"
                )

        def parameter(name: str, fallback: object):
            self.declare_parameter(name, config.get(name, fallback))
            return self.get_parameter(name).value

        self.mode = str(parameter("mode", "simulated"))
        if self.mode not in ("simulated", "real"):
            raise ValueError("mode must be 'simulated' or 'real'")
        hardware_opt_in = parameter("real_hardware_enabled", False)
        if not isinstance(hardware_opt_in, bool):
            raise TypeError("real_hardware_enabled must be boolean")
        self.real_hardware_enabled = hardware_opt_in
        self.sampling_rate_hz = float(parameter("sampling_rate_hz", 1000.0))
        self.channels = int(parameter("channels", 2))
        self.window_samples = int(parameter("window_samples", 500))
        self.period_seconds = float(parameter("period_seconds", 0.5))
        if not math.isfinite(self.period_seconds) or self.period_seconds <= 0:
            raise ValueError("period_seconds must be finite and positive")
        self.contact_quality = float(
            parameter("contact_quality", 1.0 if self.mode == "simulated" else 0.0)
        )
        seed = int(parameter("seed", 0))
        serial_config = config.get("serial", {})
        if not isinstance(serial_config, dict):
            raise TypeError("serial config must be an object")
        self.serial_port = str(parameter("serial_port", serial_config.get("port", "")))
        self.baudrate = int(parameter("baudrate", serial_config.get("baudrate", 115200)))
        self.serial_timeout_seconds = float(
            parameter("serial_timeout_seconds", serial_config.get("timeout_seconds", 0.2))
        )
        quality_options = {
            "sampling_rate_hz": self.sampling_rate_hz,
            "expected_channels": self.channels,
            "minimum_window_seconds": float(parameter("minimum_window_seconds", 0.1)),
            "saturation_full_scale": float(parameter("saturation_full_scale", 1.0)),
            "saturation_threshold": float(parameter("saturation_threshold", 0.98)),
            "maximum_saturation_fraction": float(parameter("maximum_saturation_fraction", 0.01)),
            "minimum_contact_quality": float(parameter("minimum_contact_quality", 0.6)),
        }

        self.publisher = self.create_publisher(String, TOPIC, 10)
        self.sequence = 0
        self.source = None
        self._source_error: str | None = None
        self.decoder: SilentSpeechDecoder
        if self.mode == "simulated":
            commands = parameter("simulated_commands", ["STOP"])
            if isinstance(commands, str):
                commands = [commands]
            self.source = SimulatedEMGSource(
                commands,
                sampling_rate_hz=self.sampling_rate_hz,
                window_samples=self.window_samples,
                channels=self.channels,
                seed=seed,
            )
            self.decoder = SimulatedSilentSpeechDecoder(
                confidence=float(parameter("simulated_confidence", 0.9)),
                seed=seed,
                **quality_options,
            )
            self.get_logger().info("Silent-speech input is simulated; no hardware was opened")
        else:
            self.decoder = FeatureThresholdSilentSpeechDecoder(
                maximum_distance=float(parameter("maximum_distance", 2.0)),
                minimum_margin=float(parameter("minimum_margin", 0.05)),
                temperature=float(parameter("temperature", 0.5)),
                **quality_options,
            )
            calibration_path = str(parameter("calibration_path", ""))
            if calibration_path:
                try:
                    assert isinstance(self.decoder, FeatureThresholdSilentSpeechDecoder)
                    self.decoder.load_calibration(calibration_path)
                except (OSError, ValueError) as exc:
                    self._source_error = f"calibration_load_failed:{type(exc).__name__}"
                    self.get_logger().error(f"Personal EMG calibration rejected: {exc}")
            if self.real_hardware_enabled is not True:
                self._source_error = "real_hardware_not_explicitly_enabled"
                self.get_logger().error(
                    "Real EMG requested without real_hardware_enabled:=true; STOP only"
                )
            else:
                try:
                    self.source = SerialEMGSource(
                        self.serial_port,
                        baudrate=self.baudrate,
                        timeout_seconds=self.serial_timeout_seconds,
                        channels=self.channels,
                        window_samples=self.window_samples,
                        enabled=True,
                    )
                except Exception as exc:  # noqa: BLE001 - arbitrary serial backends fail closed
                    self._source_error = f"hardware_open_failed:{type(exc).__name__}"
                    self.get_logger().error(f"Real EMG source unavailable: {exc}")
        self.timer = self.create_timer(self.period_seconds, self.publish_next)

    def publish_reading(self, reading: ChannelReading) -> None:
        message = String()
        message.data = reading.to_json()
        self.publisher.publish(message)

    def publish_failure(self, reason: str) -> None:
        calibration_id = getattr(getattr(self, "decoder", None), "calibration_id", None)
        self.publish_reading(
            invalid_silent_speech_reading(
                reason,
                created_at=time.time(),
                sequence=getattr(self, "sequence", 0),
                source_id="serial_emg" if getattr(self, "mode", "real") == "real" else "simulation",
                calibration_id=calibration_id,
                metadata={"mode": getattr(self, "mode", "unknown"), "fail_closed": True},
            )
        )

    def publish_next(self) -> None:
        sequence = self.sequence
        try:
            if self._source_error is not None:
                raise RuntimeError(self._source_error)
            if self.source is None:
                raise RuntimeError("emg_source_unavailable")
            frame = self.source.read_window()
            if isinstance(frame, EMGFrame):
                samples = frame.samples
                contact_quality = frame.contact_quality
                cue = frame.cue
            else:
                samples = frame
                contact_quality = self.contact_quality
                cue = None
            if self.mode == "real":
                if cue is not None:
                    raise ValueError("real hardware cannot use a simulation cue")
                # A bare serial stream has no electrode measurement; the external acquisition
                # quality input defaults to zero in real mode and must be explicitly supplied.
                if not isinstance(frame, EMGFrame):
                    contact_quality = self.contact_quality
                cue = None
            reading = self.decoder.decode(
                samples,
                created_at=time.time(),
                sequence=sequence,
                contact_quality=contact_quality,
                source_id="simulation" if self.mode == "simulated" else "serial_emg",
                cue=cue,
            )
            self.publish_reading(reading)
        except Exception as exc:  # noqa: BLE001 - ROS callbacks must not leak hardware failures
            self.get_logger().error(f"Silent-speech acquisition failed closed: {exc}")
            self.publish_failure(f"acquisition_error:{type(exc).__name__}")
        finally:
            self.sequence = sequence + 1

    def close(self) -> None:
        if self.source is not None:
            self.source.close()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = SilentSpeechInputNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.publish_failure("node_shutdown")
            node.close()
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
