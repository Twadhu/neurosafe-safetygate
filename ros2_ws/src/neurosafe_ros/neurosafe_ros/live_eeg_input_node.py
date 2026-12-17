from __future__ import annotations

import json
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from neurosafe.eeg_hierarchical import extract_multiscale_epoch_features
from neurosafe.live_eeg import (
    CALIBRATION_CONDITIONS,
    EEGChunkValidator,
    LiveEEGConverter,
    LSLEEGSource,
    PersonalCalibration,
    SimulatedLiveEEGDecoder,
    SimulatedLiveEEGSource,
    SklearnEEGDecoder,
    log_variance_features,
)


class LiveEEGInputNode(Node):
    """Calibrated live EEG channel publisher; recorded replay remains a separate node."""

    def __init__(self) -> None:
        super().__init__("neurosafe_live_eeg_input")
        self.declare_parameter("config_path", "config/live_eeg.json")
        config_path = str(self.get_parameter("config_path").value)
        config: dict[str, object] = {}
        if config_path:
            try:
                loaded = json.loads(Path(config_path).read_text(encoding="utf-8"))
                if not isinstance(loaded, dict):
                    raise TypeError("live EEG config must be a JSON object")
                if (
                    loaded.get("schema") != "neurosafe.live-eeg-config"
                    or loaded.get("version") != 1
                ):
                    raise ValueError("unsupported live EEG config schema or version")
                config = loaded
            except FileNotFoundError:
                self.get_logger().warning(
                    "Live EEG config not found; using simulated safe defaults"
                )
        quality = config.get("quality", {})
        if not isinstance(quality, dict):
            raise TypeError("live EEG quality config must be an object")

        def declare(name: str, fallback):
            self.declare_parameter(name, config.get(name, fallback))

        declare("source_mode", "simulated")
        declare("real_eeg_opt_in", False)
        declare("channel_names", ["C3", "C4"])
        declare("chunk_size", 128)
        declare("sampling_rate_hz", 128.0)
        declare("period_seconds", 0.0)
        declare("seed", 7)
        declare("lsl_stream_name", "")
        declare("lsl_stream_type", "EEG")
        declare("lsl_resolve_timeout_seconds", 5.0)
        declare("decoder_joblib", "")
        declare("feature_profile", "")
        declare("calibration_path", "")
        declare("load_calibration", False)
        declare("rest_calibration_windows", 8)
        declare("movement_calibration_windows_per_class", 4)
        declare("maximum_false_motion_rate", 0.10)
        declare("maximum_wrong_direction_rate", 0.20)
        declare("maximum_peak_to_peak_uv", quality.get("maximum_peak_to_peak_uv", 250.0))
        declare("minimum_peak_to_peak_uv", quality.get("minimum_peak_to_peak_uv", 0.5))
        declare(
            "maximum_bad_channel_fraction",
            quality.get("maximum_bad_channel_fraction", 0.25),
        )
        declare("maximum_age_seconds", 0.0)

        self.mode = str(self.get_parameter("source_mode").value).lower()
        if self.mode not in ("simulated", "real", "lsl"):
            raise ValueError("source_mode must be simulated or real/lsl")
        if self.mode != "simulated" and self.get_parameter("real_eeg_opt_in").value is not True:
            raise ValueError("Real EEG requires source_mode=real and real_eeg_opt_in:=true")

        chunk_size = int(self.get_parameter("chunk_size").value)
        configured_rate = float(self.get_parameter("sampling_rate_hz").value)
        if self.mode == "simulated":
            self.source = SimulatedLiveEEGSource(
                channel_names=list(self.get_parameter("channel_names").value),
                sampling_rate_hz=configured_rate,
                chunk_size=chunk_size,
                seed=int(self.get_parameter("seed").value),
                start_time=time.time() - chunk_size / configured_rate,
                rest_chunks=int(self.get_parameter("rest_calibration_windows").value),
                movement_chunks_per_class=int(
                    self.get_parameter("movement_calibration_windows_per_class").value
                ),
            )
            decoder = SimulatedLiveEEGDecoder()
            feature_extractor = log_variance_features
            feature_profile = "log_variance_v1"
        else:
            self.source = LSLEEGSource(
                stream_name=str(self.get_parameter("lsl_stream_name").value) or None,
                stream_type=str(self.get_parameter("lsl_stream_type").value),
                resolve_timeout_s=float(self.get_parameter("lsl_resolve_timeout_seconds").value),
                chunk_size=chunk_size,
            )
            self.source.open()
            model_path = Path(str(self.get_parameter("decoder_joblib").value))
            if not model_path.is_file():
                raise FileNotFoundError(
                    "Real EEG requires an explicit fitted three-class decoder_joblib artifact"
                )
            try:
                import joblib
            except ImportError as exc:
                raise RuntimeError(
                    "decoder_joblib requires the optional joblib dependency"
                ) from exc
            artifact = joblib.load(model_path)
            model = (
                artifact.get("single_stage_pipeline") if isinstance(artifact, dict) else artifact
            )
            if model is None:
                raise ValueError("decoder artifact does not contain single_stage_pipeline")
            decoder = SklearnEEGDecoder(model)
            feature_profile = "multiscale_motor_cortex_logvariance_v1"

            def feature_extractor(samples):
                features = extract_multiscale_epoch_features(
                    samples.T[None, :, :],
                    self.source.sampling_rate_hz,
                    self.source.channel_names,
                )
                return features[0]

        requested_profile = str(self.get_parameter("feature_profile").value)
        if requested_profile and requested_profile != feature_profile:
            raise ValueError(f"This node path requires feature_profile={feature_profile}")

        calibration_path = str(self.get_parameter("calibration_path").value)
        load_calibration = bool(self.get_parameter("load_calibration").value)
        calibration = None
        if load_calibration:
            if not calibration_path:
                raise ValueError("load_calibration requires calibration_path")
            calibration = PersonalCalibration.load(calibration_path)

        maximum_age = float(self.get_parameter("maximum_age_seconds").value)
        validator = EEGChunkValidator(
            self.source.channel_names,
            self.source.sampling_rate_hz,
            maximum_peak_to_peak_uv=float(self.get_parameter("maximum_peak_to_peak_uv").value),
            minimum_peak_to_peak_uv=float(self.get_parameter("minimum_peak_to_peak_uv").value),
            maximum_bad_channel_fraction=float(
                self.get_parameter("maximum_bad_channel_fraction").value
            ),
            maximum_age_s=maximum_age if maximum_age > 0 else None,
        )
        self.converter = LiveEEGConverter(
            channel_names=self.source.channel_names,
            sampling_rate_hz=self.source.sampling_rate_hz,
            decoder=decoder,
            feature_extractor=feature_extractor,
            feature_profile=feature_profile,
            minimum_rest_windows=int(self.get_parameter("rest_calibration_windows").value),
            minimum_movement_windows_per_class=int(
                self.get_parameter("movement_calibration_windows_per_class").value
            ),
            maximum_false_motion_rate=float(self.get_parameter("maximum_false_motion_rate").value),
            maximum_wrong_direction_rate=float(
                self.get_parameter("maximum_wrong_direction_rate").value
            ),
            validator=validator,
            calibration_path=calibration_path or None,
            calibration=calibration,
        )

        self.condition_override: str | None = None
        self.publisher = self.create_publisher(String, "/neurosafe/channels/eeg", 10)
        self.condition_subscription = self.create_subscription(
            String, "/neurosafe/live_eeg/calibration_condition", self.on_condition, 10
        )
        period = float(self.get_parameter("period_seconds").value)
        if period == 0.0:
            period = chunk_size / self.source.sampling_rate_hz
        if not math.isfinite(period) or period <= 0:
            raise ValueError("period_seconds must be finite and positive, or zero for auto mode")
        self.timer = self.create_timer(period, self.publish_next)
        self._last_state = None
        self.get_logger().info(
            f"Live EEG source={self.mode}; state={self.converter.state.value}; "
            "synthetic output is not a performance or headset-compatibility claim"
        )

    def on_condition(self, message: String) -> None:
        """Set an external calibration cue; empty/NONE clears it without implying REST."""

        try:
            raw = message.data.strip()
            if raw.startswith("{"):
                raw = str(json.loads(raw).get("condition", "NONE"))
            condition = raw.upper()
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
            return
        if condition in ("", "NONE", "UNKNOWN"):
            self.condition_override = None
        elif condition in CALIBRATION_CONDITIONS:
            self.condition_override = condition

    def set_calibration_condition(self, condition: str | None) -> None:
        if condition is None:
            self.condition_override = None
        elif condition in CALIBRATION_CONDITIONS:
            self.condition_override = condition
        else:
            raise ValueError("condition must be REST, LEFT, RIGHT, or None")

    def publish_reading(self, reading) -> None:
        message = String()
        message.data = reading.to_json()
        self.publisher.publish(message)
        if reading.metadata.get("state") != self._last_state:
            self._last_state = reading.metadata.get("state")
            self.get_logger().info(f"Live EEG state={self._last_state}")

    def publish_stop(self, reason: str) -> None:
        self.publish_reading(self.converter.stop_reading(reason, created_at=time.time()))

    def publish_next(self) -> None:
        try:
            chunk = self.source.read(timeout_s=0.1 if self.mode != "simulated" else 0.0)
            if chunk is None:
                self.publish_stop("no_eeg_window")
                return
            condition = self.condition_override
            if self.mode == "simulated" and condition is None:
                condition = chunk.condition
            reading = self.converter.process_chunk(chunk, condition=condition, now=time.time())
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.get_logger().error(f"Live EEG input rejected: {exc}")
            self.publish_stop("live_eeg_source_error")
            return
        self.publish_reading(reading)

    def close(self) -> None:
        self.source.close()


def main(args=None) -> None:
    rclpy.init(args=args)
    try:
        node = LiveEEGInputNode()
    except Exception:
        rclpy.shutdown()
        raise
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish_stop("node_shutdown")
        node.close()
        node.destroy_node()
        rclpy.shutdown()
