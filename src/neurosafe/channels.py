"""Intent channels (EEG, voice, silent speech) and the per-channel SafetyGate policy.

Only the EEG channel here is real: it is the decoder's probabilities on recorded people.
The voice and silent-speech channels are *simulated* with documented error models, because the
hardware is not available. Anything measured with them describes the circuit under those
assumptions, not a microphone or a throat sensor.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np

from .models import Command, Prediction, RobotContext, SafetyResult
from .safety_gate import SafetyGate, SafetyGateConfig
from .spiking_brain import COMMANDS

EEG, VOICE, THROAT = "eeg", "voice", "throat"
CHANNELS = (EEG, VOICE, THROAT)
_INDEX = {command: index for index, command in enumerate(COMMANDS)}


def eeg_vector(probabilities: Iterable[float], mode: str) -> np.ndarray:
    """Place a three-class EEG decoder output on the five-command axis.

    ``steering`` decoders output (rest, left, right); ``longitudinal`` ones (rest, forward, back)
    (PhysioNet imagery of both fists and both feet). The classes a mode cannot output stay 0.
    """

    values = np.asarray(list(probabilities), dtype=float)
    if values.shape != (3,) or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("an EEG reading is three finite, non-negative probabilities")
    names = {"steering": (Command.LEFT, Command.RIGHT), "longitudinal": (Command.FORWARD, Command.BACK)}
    if mode not in names:
        raise ValueError("mode must be 'steering' or 'longitudinal'")
    out = np.zeros(len(COMMANDS))
    out[_INDEX[Command.STOP]] = values[0]
    out[_INDEX[names[mode][0]]] = values[1]
    out[_INDEX[names[mode][1]]] = values[2]
    return out


@dataclass(frozen=True)
class ChannelModel:
    """Error model of a simulated recogniser. Every number is an assumption, listed in the docs.

    ``accuracy``: chance a spoken command is recognised correctly. ``speak_probability``: chance
    the user issues the command at all on a motion trial (otherwise the channel stays silent and
    the other channels must carry it). ``false_activation``: chance the channel hears a command
    when the user wants none (other speakers, noise, a swallow). ``confidence_*``: mean logit
    margin the recogniser reports when right or wrong; the gap between them is how informative
    its confidence is.
    """

    accuracy: float = 0.90
    speak_probability: float = 0.90
    false_activation: float = 0.04
    confidence_right: float = 3.2
    confidence_wrong: float = 1.8
    confidence_spread: float = 0.8
    logit_noise: float = 0.5

    def __post_init__(self) -> None:
        for name in ("accuracy", "speak_probability", "false_activation"):
            value = getattr(self, name)
            if not (isfinite(value) and 0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("confidence_right", "confidence_wrong", "confidence_spread", "logit_noise"):
            value = getattr(self, name)
            if not (isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and non-negative")

    def with_accuracy(self, accuracy: float) -> ChannelModel:
        return replace(self, accuracy=accuracy)


VOICE_MODEL = ChannelModel(accuracy=0.90, speak_probability=0.90, false_activation=0.05)
THROAT_MODEL = ChannelModel(accuracy=0.85, speak_probability=0.95, false_activation=0.03)


def simulate_channel(
    truth: np.ndarray, model: ChannelModel, segments: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Readings (B, S, K) and presence (B,) for a recogniser listening during each trial.

    ``truth`` holds command indices on the five-command axis; STOP means "the user wants none".
    A silent channel (``present`` False) sends nothing, so it neither helps nor hurts.
    """

    kinds = len(COMMANDS)
    stop = _INDEX[Command.STOP]
    count = len(truth)
    wants_motion = truth != stop
    speaks = wants_motion & (rng.random(count) < model.speak_probability)
    false_alarm = ~wants_motion & (rng.random(count) < model.false_activation)
    present = speaks | false_alarm
    correct = rng.random(count) < model.accuracy
    motion = [index for index in range(kinds) if index != stop]
    wrong_pick = rng.choice(motion, size=count)
    heard = np.where(speaks & correct, truth, wrong_pick)
    margin_mean = np.where(speaks & correct, model.confidence_right, model.confidence_wrong)
    margin = np.maximum(0.0, margin_mean + model.confidence_spread * rng.standard_normal(count))
    logits = model.logit_noise * rng.standard_normal((count, segments, kinds))
    logits[np.arange(count), :, heard] += margin[:, None]
    logits[:, :, stop] -= 1.0  # a recogniser that heard a word is not voting for "nothing"
    logits -= logits.max(axis=2, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=2, keepdims=True)
    return probabilities, present


@dataclass(frozen=True)
class ChannelPolicy:
    """Confidence thresholds per set of agreeing sources; the physical checks never change.

    A command confirmed by a second, independent channel needs less confidence than one resting
    on a single channel, and a clearly spoken command needs less than a motor-imagery one. Hard
    stops (obstacles, emergency stop, stale or invalid data, rear clearance) are evaluated by the
    same ``SafetyGate`` code for every source.
    """

    eeg_only: tuple[float, float] = (0.80, 0.60)
    voice_only: tuple[float, float] = (0.70, 0.50)
    throat_only: tuple[float, float] = (0.70, 0.50)
    two_channels: tuple[float, float] = (0.60, 0.45)
    three_channels: tuple[float, float] = (0.55, 0.40)

    def thresholds(self, sources: frozenset[str]) -> tuple[float, float]:
        if len(sources) >= 3:
            return self.three_channels
        if len(sources) == 2:
            return self.two_channels
        if sources == frozenset({VOICE}):
            return self.voice_only
        if sources == frozenset({THROAT}):
            return self.throat_only
        return self.eeg_only  # EEG alone, and any unknown source, get the strictest setting

    def validate(self) -> None:
        for pair in (self.eeg_only, self.voice_only, self.throat_only, self.two_channels,
                     self.three_channels):
            if not 0 <= pair[1] <= pair[0] <= 1:
                raise ValueError("each policy pair must satisfy 0 <= restrict <= execute <= 1")


class PolicyGate:
    """``SafetyGate`` whose confidence thresholds depend on which channels agree."""

    def __init__(self, config: SafetyGateConfig | None = None,
                 policy: ChannelPolicy | None = None) -> None:
        self.config = config or SafetyGateConfig()
        self.policy = policy or ChannelPolicy()
        self.policy.validate()
        self._gates: dict[tuple[float, float], SafetyGate] = {}
        SafetyGate(self.config)  # validate the base configuration now

    def _gate_for(self, sources: frozenset[str]) -> SafetyGate:
        execute, restrict = self.policy.thresholds(sources)
        key = (execute, restrict)
        if key not in self._gates:
            self._gates[key] = SafetyGate(
                replace(self.config, execute_threshold=execute, restrict_threshold=restrict)
            )
        return self._gates[key]

    def evaluate(
        self, prediction: Prediction, context: RobotContext, sources: Iterable[str] = (EEG,)
    ) -> SafetyResult:
        return self._gate_for(frozenset(sources)).evaluate(prediction, context)
