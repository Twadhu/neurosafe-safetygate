from __future__ import annotations

import builtins
import importlib.util
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from neurosafe.intent_channels import ChannelReading
from neurosafe.live_eeg import (
    CALIBRATION_VERSION,
    CalibrationState,
    EEGChunkValidator,
    LiveEEGConverter,
    LSLEEGSource,
    PersonalCalibration,
    SimulatedLiveEEGDecoder,
    SimulatedLiveEEGSource,
)


def make_converter(source, **kwargs):
    return LiveEEGConverter(
        channel_names=source.channel_names,
        sampling_rate_hz=source.sampling_rate_hz,
        decoder=SimulatedLiveEEGDecoder(),
        minimum_rest_windows=5,
        minimum_movement_windows_per_class=2,
        **kwargs,
    )


def test_simulated_source_is_deterministic_and_has_real_calibration_blocks():
    first = SimulatedLiveEEGSource(rest_chunks=5, movement_chunks_per_class=2, seed=19)
    second = SimulatedLiveEEGSource(rest_chunks=5, movement_chunks_per_class=2, seed=19)
    first_chunks = [first.read() for _ in range(10)]
    second_chunks = [second.read() for _ in range(10)]

    for left, right in zip(first_chunks, second_chunks, strict=True):
        assert np.array_equal(left.samples, right.samples)
        assert np.array_equal(left.timestamps, right.timestamps)
        assert left.condition == right.condition
    assert [chunk.condition for chunk in first_chunks[:5]] == ["REST"] * 5
    assert [chunk.condition for chunk in first_chunks[5:7]] == ["LEFT"] * 2
    assert [chunk.condition for chunk in first_chunks[7:9]] == ["RIGHT"] * 2
    assert first_chunks[0].samples.shape == (128, 2)
    assert np.all(np.diff(first_chunks[0].timestamps) > 0)


def test_validator_checks_layout_alignment_timestamps_and_finite_samples():
    source = SimulatedLiveEEGSource(rest_chunks=5)
    chunk = source.read()
    validator = EEGChunkValidator(source.channel_names, source.sampling_rate_hz)
    validated = validator.validate(chunk, now=chunk.created_at)
    assert validated.quality["signal_quality_ok"]

    with pytest.raises(ValueError, match="channel names"):
        validator.validate(replace(chunk, channel_names=("C4", "C3")))
    with pytest.raises(ValueError, match="align"):
        validator.validate(replace(chunk, timestamps=chunk.timestamps[:-1]))
    nonmonotonic = chunk.timestamps.copy()
    nonmonotonic[-1] = nonmonotonic[-2]
    with pytest.raises(ValueError, match="strictly increasing"):
        validator.validate(replace(chunk, timestamps=nonmonotonic))
    invalid = chunk.samples.copy()
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validator.validate(replace(chunk, samples=invalid))
    with pytest.raises(ValueError, match="future"):
        validator.validate(chunk, now=chunk.created_at - 1.0)
    stale_validator = EEGChunkValidator(
        source.channel_names, source.sampling_rate_hz, maximum_age_s=0.1
    )
    with pytest.raises(ValueError, match="stale"):
        stale_validator.validate(chunk, now=chunk.created_at + 1.0)


def test_lsl_import_is_lazy_and_has_actionable_optional_dependency_error(monkeypatch):
    source = LSLEEGSource()
    assert source.channel_names == ()
    real_import = builtins.__import__

    def no_pylsl(name, *args, **kwargs):
        if name == "pylsl":
            raise ImportError("not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_pylsl)
    with pytest.raises(RuntimeError, match="optional 'pylsl'"):
        source.open()


def test_protocol_requires_rest_then_both_movement_classes_before_movement():
    source = SimulatedLiveEEGSource(rest_chunks=5, movement_chunks_per_class=2)
    converter = make_converter(source)

    premature = converter.process_chunk(source.read(), condition="LEFT")
    assert converter.state == CalibrationState.REST_CALIBRATION
    assert not premature.valid
    assert max(premature.probabilities, key=premature.probabilities.get).value == "STOP"

    source = SimulatedLiveEEGSource(rest_chunks=5, movement_chunks_per_class=2)
    converter = make_converter(source)
    readings = []
    for _ in range(5):
        readings.append(converter.process_chunk(source.read()))
    assert converter.state == CalibrationState.MOVEMENT_CALIBRATION
    assert all(not reading.valid for reading in readings)

    readings.extend(converter.process_chunk(source.read()) for _ in range(2))
    assert converter.state == CalibrationState.MOVEMENT_CALIBRATION
    assert converter.status["right_windows"] == 0
    readings.extend(converter.process_chunk(source.read()) for _ in range(2))
    assert converter.state == CalibrationState.READY
    assert all(not reading.valid for reading in readings)
    assert all(
        max(reading.probabilities, key=reading.probabilities.get).value == "STOP"
        for reading in readings
    )

    # The first post-calibration synthetic REST window may decode/abstain, but is quality checked.
    ready = converter.process_chunk(source.read())
    assert ready.valid
    assert ready.calibration_id == converter.calibration.calibration_id
    decoded = ChannelReading.from_json(ready.to_json())
    assert decoded.channel == "eeg"


def test_unlabelled_real_windows_never_count_as_rest_or_movement_calibration():
    source = SimulatedLiveEEGSource(rest_chunks=5, movement_chunks_per_class=2)
    converter = make_converter(source)
    for _ in range(5):
        # Remove the synthetic cue to model an unlabelled external stream.
        chunk = replace(source.read(), condition=None)
        reading = converter.process_chunk(chunk)
        assert not reading.valid
    assert converter.state == CalibrationState.REST_CALIBRATION
    assert converter.status["rest_windows"] == 0


def test_quality_rejection_fails_closed_and_does_not_advance_calibration():
    source = SimulatedLiveEEGSource(rest_chunks=5)
    converter = make_converter(source)
    chunk = source.read()
    flat = replace(chunk, samples=np.zeros_like(chunk.samples))
    reading = converter.process_chunk(flat)
    assert not reading.valid
    assert reading.metadata["reason"] == "signal_quality_rejected"
    assert converter.status["rest_windows"] == 0
    assert converter.status["quality_rejected_count"] == 1


def test_artifact_is_versioned_aggregate_only_and_round_trips(tmp_path):
    path = tmp_path / "personal.json"
    source = SimulatedLiveEEGSource(rest_chunks=5, movement_chunks_per_class=2)
    converter = make_converter(source, calibration_path=path)
    for _ in range(9):
        converter.process_chunk(source.read())
    assert converter.state == CalibrationState.READY

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == CALIBRATION_VERSION
    assert payload["schema"] == "neurosafe.live-eeg-personal-calibration"
    assert {"rest_center", "rest_scale", "metrics"} <= set(payload)
    assert not {"samples", "timestamps", "features", "probabilities", "epochs"} & set(payload)
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0

    restored = PersonalCalibration.load(path)
    resumed = make_converter(source, calibration=restored)
    assert resumed.state == CalibrationState.READY
    assert resumed.calibration.calibration_id == converter.calibration.calibration_id
    assert resumed.status["rest_windows"] == 0


def test_artifact_rejects_unknown_fields_and_wrong_decoder_binding(tmp_path):
    source = SimulatedLiveEEGSource(rest_chunks=5, movement_chunks_per_class=2)
    converter = make_converter(source)
    for _ in range(9):
        converter.process_chunk(source.read())
    payload = converter.calibration.to_payload()
    payload["raw_samples"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="invalid"):
        PersonalCalibration.from_payload(payload)

    class DifferentDecoder(SimulatedLiveEEGDecoder):
        pass

    other = LiveEEGConverter(
        channel_names=source.channel_names,
        sampling_rate_hz=source.sampling_rate_hz,
        decoder=DifferentDecoder(),
        minimum_rest_windows=5,
        minimum_movement_windows_per_class=2,
    )
    with pytest.raises(ValueError, match="different decoder"):
        other._load_calibration(converter.calibration)


def test_overlapping_windows_and_bad_decoder_outputs_fail_closed():
    source = SimulatedLiveEEGSource(rest_chunks=5)
    converter = make_converter(source)
    chunk = source.read()
    converter.process_chunk(chunk)
    duplicate = converter.process_chunk(chunk)
    assert not duplicate.valid
    assert duplicate.metadata["reason"] == "invalid_eeg_window"

    class BadDecoder:
        def decode(self, features):
            return {"REST": float("nan"), "LEFT": 0.0, "RIGHT": 0.0}

    bad_source = SimulatedLiveEEGSource(rest_chunks=5)
    bad = LiveEEGConverter(
        channel_names=bad_source.channel_names,
        sampling_rate_hz=bad_source.sampling_rate_hz,
        decoder=BadDecoder(),
        minimum_rest_windows=5,
        minimum_movement_windows_per_class=2,
    )
    for _ in range(5):
        result = bad.process_chunk(bad_source.read())
    assert bad.state == CalibrationState.REST_CALIBRATION
    assert not result.valid
    assert result.metadata["reason"] == "calibration_feature_or_decoder_rejected"


def test_live_config_is_simulated_and_real_requires_explicit_opt_in():
    with open("config/live_eeg.json", encoding="utf-8") as stream:
        config = json.load(stream)
    assert config["source_mode"] == "simulated"
    assert config["real_eeg_opt_in"] is False
    assert config["topic"] == "/neurosafe/channels/eeg"
    assert config["decoder_joblib"] == ""


def test_ros_node_loads_config_and_preserves_parameter_overrides(tmp_path, monkeypatch):
    config = {
        "schema": "neurosafe.live-eeg-config",
        "version": 1,
        "source_mode": "simulated",
        "real_eeg_opt_in": False,
        "chunk_size": 32,
        "sampling_rate_hz": 64.0,
        "period_seconds": 0.25,
        "rest_calibration_windows": 3,
        "movement_calibration_windows_per_class": 1,
    }
    config_path = tmp_path / "live.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    overrides = {"config_path": str(config_path), "rest_calibration_windows": 6}

    class FakeNode:
        def __init__(self, _name):
            self.parameters = {}

        def declare_parameter(self, name, default):
            value = overrides.get(name, default)
            self.parameters[name] = SimpleNamespace(value=value)

        def get_parameter(self, name):
            return self.parameters[name]

        def create_publisher(self, *_args):
            return SimpleNamespace(publish=lambda _message: None)

        def create_subscription(self, *_args):
            return object()

        def create_timer(self, period, _callback):
            self.period = period
            return object()

        def get_logger(self):
            return SimpleNamespace(
                info=lambda *_args: None,
                warning=lambda *_args: None,
                error=lambda *_args: None,
            )

    rclpy = ModuleType("rclpy")
    rclpy_node = ModuleType("rclpy.node")
    rclpy_node.Node = FakeNode
    std_msgs = ModuleType("std_msgs")
    std_msgs_msg = ModuleType("std_msgs.msg")
    std_msgs_msg.String = type("String", (), {})
    monkeypatch.setitem(sys.modules, "rclpy", rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.node", rclpy_node)
    monkeypatch.setitem(sys.modules, "std_msgs", std_msgs)
    monkeypatch.setitem(sys.modules, "std_msgs.msg", std_msgs_msg)

    module_path = (
        Path(__file__).parents[1] / "ros2_ws/src/neurosafe_ros/neurosafe_ros/live_eeg_input_node.py"
    )
    spec = importlib.util.spec_from_file_location("_live_eeg_input_node_test", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    node = module.LiveEEGInputNode()

    assert node.source.chunk_size == 32
    assert node.source.sampling_rate_hz == 64.0
    assert node.source.rest_chunks == 6  # Explicit ROS parameter wins over the file's value.
    assert node.source.movement_chunks_per_class == 1
    assert node.period == 0.25
    assert node.mode == "simulated"
