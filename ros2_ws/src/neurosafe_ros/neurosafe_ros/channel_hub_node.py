from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from neurosafe.channels import THROAT_MODEL, VOICE_MODEL, simulate_channel
from neurosafe.fusion_study import COMMANDS, load_eeg
from neurosafe.models import Command
from neurosafe.ros_adapter import parse_intent_script

STEERING_FILE = "eeg_steering_window_probs.npz"
LONGITUDINAL_FILE = "eeg_longitudinal_window_probs.npz"
VALID_CHANNELS = ("eeg", "voice", "throat")


class ChannelHubNode(Node):
    """Simulated multichannel intent source for the fusion brain.

    What is real: the EEG windows are the decoder's recorded probabilities on held-out
    PhysioNet people. What is simulated: the true intent (a script, or what the planned route
    needs) and the voice and silent-speech recognisers, which follow the error models in
    ``neurosafe.channels`` (assumed accuracies, not measurements). Each ``trial`` is three EEG
    windows, one published every ``period_seconds``; the recognisers are drawn once per trial.
    """

    def __init__(self) -> None:
        super().__init__("neurosafe_channel_hub")
        self.declare_parameter("windows_dir", "reports/fusion_study")
        self.declare_parameter("enabled_channels", "eeg,voice,throat")
        self.declare_parameter("period_seconds", 0.3)
        self.declare_parameter("intent_script", "")
        self.declare_parameter("guided", False)
        self.declare_parameter("seed", 0)
        self.declare_parameter("voice_accuracy", VOICE_MODEL.accuracy)
        self.declare_parameter("throat_accuracy", THROAT_MODEL.accuracy)
        self.declare_parameter("person_split", "test")

        self.channels = tuple(
            name.strip()
            for name in str(self.get_parameter("enabled_channels").value).split(",")
            if name.strip()
        )
        if not self.channels or any(name not in VALID_CHANNELS for name in self.channels):
            raise ValueError("enabled_channels must list eeg, voice and/or throat")
        period = float(self.get_parameter("period_seconds").value)
        if not math.isfinite(period) or period <= 0:
            raise ValueError("period_seconds must be a finite positive number")
        self.script = parse_intent_script(str(self.get_parameter("intent_script").value))
        self.guided = bool(self.get_parameter("guided").value)
        self.rng = np.random.default_rng(int(self.get_parameter("seed").value))
        self.voice_model = VOICE_MODEL.with_accuracy(
            float(self.get_parameter("voice_accuracy").value))
        self.throat_model = THROAT_MODEL.with_accuracy(
            float(self.get_parameter("throat_accuracy").value))

        directory = Path(str(self.get_parameter("windows_dir").value))
        split = str(self.get_parameter("person_split").value)
        self.pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for mode, filename in (("steering", STEERING_FILE), ("longitudinal", LONGITUDINAL_FILE)):
            readings, truth, _, splits = load_eeg(directory / filename, mode)
            keep = splits == split
            self.pools[mode] = (readings[keep], truth[keep])
        self.need = "UNKNOWN"
        self.started = time.monotonic()
        self.window = 0
        self.trial: dict[str, object] | None = None
        self.publisher = self.create_publisher(String, "/neurosafe/channel_readings", 10)
        if self.guided:
            self.create_subscription(String, "/neurosafe/status", self.on_status, 10)
        self.create_timer(period, self.tick)
        self.get_logger().info(
            f"Channel hub: channels={self.channels} script={len(self.script)} spans "
            f"guided={self.guided}"
        )

    def on_status(self, message: String) -> None:
        try:
            payload = json.loads(message.data)
            need = payload.get("operator_intent", payload.get("operator_need", "UNKNOWN"))
        except (TypeError, ValueError, AttributeError):
            return
        self.need = need if need in ("LEFT", "RIGHT", "FORWARD") else "UNKNOWN"

    def true_intent(self) -> Command:
        """What the simulated operator means right now.

        With ``guided`` on, the intent the motor node reports for following its route (FORWARD when
        on course, else LEFT or RIGHT) wins over the script. Otherwise the script runs by time, and outside it the operator rests (STOP).
        """

        if self.guided and self.need in ("LEFT", "RIGHT", "FORWARD"):
            return Command(self.need)
        elapsed = time.monotonic() - self.started
        for start, end, command in self.script:
            if start <= elapsed < end:
                return command
        return Command.STOP

    def new_trial(self, truth: Command) -> dict[str, object]:
        index = COMMANDS.index(truth)
        mode = "longitudinal" if truth in (Command.FORWARD, Command.BACK) else "steering"
        eeg, labels = self.pools[mode]
        candidates = np.flatnonzero(labels == index)
        if candidates.size == 0:
            raise RuntimeError(f"no recorded EEG trials for {truth.value}")
        windows = eeg[int(self.rng.choice(candidates))]
        target = np.array([index])
        voice, voice_present = simulate_channel(target, self.voice_model, len(windows), self.rng)
        throat, throat_present = simulate_channel(
            target, self.throat_model, len(windows), self.rng)
        return {
            "truth": truth, "eeg": windows, "voice": voice[0], "throat": throat[0],
            "voice_present": bool(voice_present[0]), "throat_present": bool(throat_present[0]),
        }

    @staticmethod
    def as_reading(vector: np.ndarray) -> dict[str, float]:
        return {command.value: float(value) for command, value in zip(COMMANDS, vector, strict=True)}

    def tick(self) -> None:
        truth = self.true_intent()
        if self.trial is None or self.trial["truth"] != truth or self.window >= 3:
            self.trial = self.new_trial(truth)
            self.window = 0
        trial, window = self.trial, self.window
        channels: dict[str, dict[str, float]] = {}
        if "eeg" in self.channels:
            channels["eeg"] = self.as_reading(trial["eeg"][window])
        if "voice" in self.channels and trial["voice_present"]:
            channels["voice"] = self.as_reading(trial["voice"][window])
        if "throat" in self.channels and trial["throat_present"]:
            channels["throat"] = self.as_reading(trial["throat"][window])
        self.window += 1
        message = String()
        message.data = json.dumps(
            {"created_at": time.time(), "truth": truth.value, "channels": channels}
        )
        self.publisher.publish(message)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ChannelHubNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
