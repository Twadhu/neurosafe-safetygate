import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from neurosafe.intent_channels import ChannelReading
from neurosafe.models import Command
from neurosafe.silent_speech import (
    FeatureThresholdSilentSpeechDecoder,
    SerialEMGSource,
    SilentSpeechDecoder,
    SimulatedEMGSource,
    SimulatedSilentSpeechDecoder,
    assess_emg_quality,
    simulate_emg_window,
    window_emg,
)


def test_complete_windowing_is_channel_first_and_drops_incomplete_tail():
    samples = np.arange(20, dtype=float).reshape(2, 10)
    windows = window_emg(samples, window_samples=4, hop_samples=3)
    assert windows.shape == (3, 2, 4)
    np.testing.assert_array_equal(windows[1], samples[:, 3:7])
    assert window_emg(samples, window_samples=20).shape == (0, 2, 20)
    with pytest.raises(ValueError, match="channels, samples"):
        window_emg(np.zeros(10), 4)


def test_quality_checks_sampling_channels_nonfinite_saturation_and_contact():
    clean = simulate_emg_window(Command.LEFT)
    assert assess_emg_quality(clean).valid
    assert "invalid_sampling_rate" in assess_emg_quality(clean, sampling_rate_hz=20).reasons
    assert "channel_mismatch" in assess_emg_quality(clean, expected_channels=3).reasons

    nonfinite = clean.copy()
    nonfinite[0, 4] = np.nan
    assert "nonfinite_samples" in assess_emg_quality(nonfinite).reasons

    saturated = clean.copy()
    saturated[:, :20] = 1.0
    quality = assess_emg_quality(saturated)
    assert not quality.valid
    assert "saturation" in quality.reasons
    assert quality.saturation_fraction > 0

    assert "poor_contact" in assess_emg_quality(clean, contact_quality=0.2).reasons
    assert "flatline_channel" in assess_emg_quality(np.zeros((2, 500))).reasons


@pytest.mark.parametrize(
    ("samples", "contact"),
    [
        (np.zeros((1, 500)), 1.0),
        (np.full((2, 500), np.nan), 1.0),
        (np.ones((2, 500)), 1.0),
        (simulate_emg_window(Command.LEFT), 0.0),
    ],
)
def test_bad_acquisition_returns_invalid_stop_instead_of_motion(samples, contact):
    decoder = SimulatedSilentSpeechDecoder(Command.FORWARD, confidence=1.0)
    reading = decoder.decode(samples, created_at=123.0, contact_quality=contact)
    assert not reading.valid
    assert reading.quality == 0.0
    assert reading.probabilities[Command.STOP] == 1.0
    assert reading.probabilities[Command.FORWARD] == 0.0
    assert reading.metadata["reason"] == "signal_quality_rejected"


def test_decoder_is_abstract_and_rejects_invalid_sampling_configuration():
    with pytest.raises(TypeError):
        SilentSpeechDecoder()
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        SimulatedSilentSpeechDecoder(sampling_rate_hz=0)


def test_simulated_decoder_is_deterministic_and_emits_complete_channel_reading():
    window = simulate_emg_window(Command.LEFT, seed=4)
    decoder = SimulatedSilentSpeechDecoder(confidence=0.85, seed=9)
    first = decoder.decode(window, created_at=100.0, sequence=3, cue=Command.LEFT)
    second = decoder.decode(window, created_at=100.0, sequence=3, cue="LEFT")
    assert first.to_payload() == second.to_payload()
    assert isinstance(first, ChannelReading)
    assert first.channel == "silent_speech"
    assert first.created_at == 100.0
    assert first.sequence == 3
    assert first.quality == 1.0
    assert first.valid
    assert first.source_id == "simulation"
    assert first.calibration_id == "simulation-seed-9"
    assert first.probabilities[Command.LEFT] == pytest.approx(0.85)
    assert sum(first.probabilities.values()) == pytest.approx(1.0)
    assert first.metadata["simulated"] is True
    assert ChannelReading.from_json(first.to_json(), now=100.0).to_payload() == first.to_payload()


def test_simulated_source_replays_identical_cues_and_samples():
    commands = [Command.STOP, Command.RIGHT]
    first = SimulatedEMGSource(commands, seed=11)
    second = SimulatedEMGSource(commands, seed=11)
    for expected in commands:
        left = first.read_window()
        right = second.read_window()
        assert left.cue == expected == right.cue
        np.testing.assert_array_equal(left.samples, right.samples)
    assert first.read_window().cue == Command.STOP


def calibration_data():
    windows = []
    labels = []
    for seed in range(6):
        for command in (Command.STOP, Command.LEFT, Command.RIGHT):
            windows.append(simulate_emg_window(command, seed=seed))
            labels.append(command)
    return windows, labels


def test_personal_feature_decoder_requires_calibration_and_round_trips_json(tmp_path):
    windows, labels = calibration_data()
    uncalibrated = FeatureThresholdSilentSpeechDecoder()
    rejected = uncalibrated.decode(windows[1], created_at=50.0)
    assert not rejected.valid
    assert rejected.probabilities[Command.STOP] == 1.0
    assert rejected.metadata["reason"] == "personal_calibration_required"

    decoder = FeatureThresholdSilentSpeechDecoder().calibrate(
        windows, labels, person_id="fixture-person"
    )
    calibration_id = decoder.calibration_id
    assert calibration_id and calibration_id.startswith("emg-")
    for command in (Command.STOP, Command.LEFT, Command.RIGHT):
        reading = decoder.decode(simulate_emg_window(command, seed=20), created_at=51.0, sequence=4)
        assert reading.valid
        assert max(reading.probabilities, key=reading.probabilities.get) == command
        assert reading.calibration_id == calibration_id
        assert reading.quality == 1.0
        assert reading.metadata["probability_semantics"] == (
            "heuristic_decision_weights_not_calibrated_accuracy"
        )

    # A command morphology absent from this calibration is not allowed to become a new intent.
    unknown = decoder.decode(simulate_emg_window(Command.FORWARD, seed=20), created_at=52.0)
    assert not unknown.valid
    assert unknown.probabilities[Command.STOP] == 1.0

    path = tmp_path / "personal.json"
    decoder.save_calibration(path)
    restored = FeatureThresholdSilentSpeechDecoder.from_calibration(path)
    assert restored.calibration_id == calibration_id
    assert restored.decode(windows[1], created_at=53.0).valid


def test_personal_calibration_rejects_bad_labels_and_bad_quality():
    windows, labels = calibration_data()
    decoder = FeatureThresholdSilentSpeechDecoder()
    with pytest.raises(ValueError, match="STOP"):
        decoder.calibrate(windows, [Command.LEFT] * len(windows))
    bad = windows.copy()
    bad[0] = bad[0].copy()
    bad[0][0, 0] = np.inf
    with pytest.raises(ValueError, match="calibration window 0"):
        decoder.calibrate(bad, labels)
    with pytest.raises(ValueError, match="poor_contact"):
        decoder.calibrate(windows, labels, contact_quality=0.1)


def test_serial_source_is_opt_in_and_lazy_with_fake_serial(monkeypatch):
    # No serial import or hardware access is attempted before explicit enablement.
    with pytest.raises(RuntimeError, match="enabled=True"):
        SerialEMGSource("fake-port", enabled=False)

    class FakeSerial:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.rows = [b"0.1,0.2\n", b"0.3,0.4\n", b"0.5,0.6\n"]
            self.closed = False

        def readline(self):
            return self.rows.pop(0)

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, "serial", SimpleNamespace(Serial=FakeSerial))
    source = SerialEMGSource("fake-port", window_samples=3, enabled=True)
    np.testing.assert_allclose(source.read_window(), [[0.1, 0.3, 0.5], [0.2, 0.4, 0.6]])
    serial = source._serial
    source.close()
    assert serial.closed


class FakeParameter:
    def __init__(self, value):
        self.value = value


class FakePublisher:
    def __init__(self, topic):
        self.topic = topic
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


class FakeNode:
    overrides: ClassVar[dict[str, object]] = {}

    def __init__(self, name):
        self.name = name
        self.parameters = dict(self.overrides)
        self.publishers = []

    def declare_parameter(self, name, default):
        self.parameters.setdefault(name, default)

    def get_parameter(self, name):
        return FakeParameter(self.parameters[name])

    def create_publisher(self, message_type, topic, depth):
        publisher = FakePublisher(topic)
        self.publishers.append(publisher)
        return publisher

    def create_timer(self, period, callback):
        return SimpleNamespace(period=period, callback=callback)

    def get_logger(self):
        return SimpleNamespace(
            info=lambda message: None, warning=lambda message: None, error=lambda message: None
        )

    def destroy_node(self):
        return None


def load_ros_node(monkeypatch, overrides):
    class String:
        def __init__(self):
            self.data = ""

    fake_rclpy = SimpleNamespace(node=SimpleNamespace(Node=FakeNode))
    monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.node", fake_rclpy.node)
    monkeypatch.setitem(
        sys.modules, "std_msgs", SimpleNamespace(msg=SimpleNamespace(String=String))
    )
    monkeypatch.setitem(sys.modules, "std_msgs.msg", SimpleNamespace(String=String))
    FakeNode.overrides = overrides
    path = (
        Path(__file__).parents[1]
        / "ros2_ws/src/neurosafe_ros/neurosafe_ros/silent_speech_input_node.py"
    )
    spec = importlib.util.spec_from_file_location("silent_speech_input_node_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ros_node_defaults_to_simulation_and_publishes_channel_schema(monkeypatch):
    module = load_ros_node(monkeypatch, {"config_path": ""})
    node = module.SilentSpeechInputNode()
    assert node.mode == "simulated"
    assert isinstance(node.source, SimulatedEMGSource)
    node.publish_next()
    publisher = node.publishers[0]
    assert publisher.topic == "/neurosafe/channels/silent_speech"
    payload = json.loads(publisher.messages[0].data)
    assert payload["channel"] == "silent_speech"
    assert payload["valid"] is True
    assert payload["probabilities"]["STOP"] > 0.8
    assert payload["source_id"] == "simulation"


def test_ros_real_mode_without_second_opt_in_fails_closed(monkeypatch):
    module = load_ros_node(
        monkeypatch,
        {"config_path": "", "mode": "real", "real_hardware_enabled": False},
    )
    node = module.SilentSpeechInputNode()
    assert node.source is None
    node.publish_next()
    payload = json.loads(node.publishers[0].messages[0].data)
    assert payload["valid"] is False
    assert payload["quality"] == 0.0
    assert payload["probabilities"]["STOP"] == 1.0
    assert "acquisition_error" in payload["metadata"]["reason"]


def test_ros_real_hardware_opt_in_must_be_a_real_boolean(monkeypatch):
    module = load_ros_node(
        monkeypatch,
        {"config_path": "", "mode": "real", "real_hardware_enabled": "false"},
    )
    with pytest.raises(TypeError, match="must be boolean"):
        module.SilentSpeechInputNode()


def test_ros_acquisition_exception_replaces_motion_with_invalid_stop(monkeypatch):
    module = load_ros_node(
        monkeypatch,
        {"config_path": "", "simulated_commands": ["FORWARD"]},
    )
    node = module.SilentSpeechInputNode()

    class BrokenSource:
        def read_window(self):
            raise TimeoutError("fixture timeout")

        def close(self):
            return None

    node.source = BrokenSource()
    node.publish_next()
    payload = json.loads(node.publishers[0].messages[0].data)
    assert payload["valid"] is False
    assert payload["probabilities"] == {
        "LEFT": 0.0,
        "RIGHT": 0.0,
        "FORWARD": 0.0,
        "BACK": 0.0,
        "STOP": 1.0,
    }
    assert payload["metadata"]["fail_closed"] is True
