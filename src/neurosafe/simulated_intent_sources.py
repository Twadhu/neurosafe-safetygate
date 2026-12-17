"""Deterministic, hardware-free scenarios for the three intent channels.

A scenario advances only when :meth:`SimulatedIntentSources.next_readings` is called.  Pass an
explicit ``now`` to reproduce wall-clock timestamps exactly.  Each returned value is either a
:class:`~neurosafe.intent_channels.ChannelReading` or ``None``; ``None`` is a transport dropout,
not an implicit motion command.  This module never creates velocity, torque, or actuator output.

The default ``agreement`` script has REST bookends and clean agreeing evidence.  Fault scenarios
are explicit opt-ins so a missing ROS parameter cannot unexpectedly inject motion or bad data.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .intent_channels import CHANNEL_NAMES, ChannelReading
from .models import Command

Readings = dict[str, ChannelReading | None]


@dataclass(frozen=True)
class _Event:
    phase: str
    commands: Mapping[str, Command]
    confidence: float = 0.92
    quality: float = 0.95
    noise: bool = False
    dropped: tuple[str, ...] = ()
    timestamp_offset_s: float = 0.0
    corrupt: bool = False


def _all(command: Command) -> Mapping[str, Command]:
    return MappingProxyType(dict.fromkeys(CHANNEL_NAMES, command))


def _repeat(event: _Event, count: int) -> tuple[_Event, ...]:
    return (event,) * count


_REST = _Event("rest", _all(Command.STOP), confidence=1.0, quality=1.0)
_AGREE = _Event("agreement", _all(Command.FORWARD))
_DISAGREE = _Event(
    "disagreement",
    MappingProxyType(
        {
            "eeg": Command.LEFT,
            "voice": Command.RIGHT,
            "silent_speech": Command.STOP,
        }
    ),
    confidence=0.88,
)
_NOISE = _Event("noise", _all(Command.FORWARD), confidence=0.55, quality=0.20, noise=True)
_STALE = _Event("stale", _all(Command.FORWARD), timestamp_offset_s=-5.0)
_FUTURE = _Event("future", _all(Command.FORWARD), timestamp_offset_s=5.0)
_CORRUPT = _Event("corrupt", _all(Command.STOP), quality=0.0, corrupt=True)

_SCRIPTS: Mapping[str, tuple[_Event, ...]] = MappingProxyType(
    {
        "rest": _repeat(_REST, 4),
        "agreement": _repeat(_REST, 2) + _repeat(_AGREE, 6) + _repeat(_REST, 2),
        "disagreement": (_REST, _AGREE) + _repeat(_DISAGREE, 4) + (_REST,),
        "noise": (_REST, _AGREE) + _repeat(_NOISE, 4) + (_REST,),
        "dropouts": (
            _REST,
            _AGREE,
            _Event("dropout_eeg", _all(Command.FORWARD), dropped=("eeg",)),
            _Event("dropout_voice", _all(Command.FORWARD), dropped=("voice",)),
            _Event(
                "dropout_silent_speech",
                _all(Command.FORWARD),
                dropped=("silent_speech",),
            ),
            _Event("dropout_all", _all(Command.FORWARD), dropped=CHANNEL_NAMES),
            _REST,
        ),
        "stale": (_REST,) + _repeat(_STALE, 3) + (_REST,),
        "future": (_REST,) + _repeat(_FUTURE, 3) + (_REST,),
        "corrupt": (_REST,) + _repeat(_CORRUPT, 3) + (_REST,),
        "fault_injection": (
            _REST,
            _AGREE,
            _AGREE,
            _DISAGREE,
            _DISAGREE,
            _NOISE,
            _NOISE,
            _Event("dropout_eeg", _all(Command.FORWARD), dropped=("eeg",)),
            _Event(
                "dropout_voice_silent_speech",
                _all(Command.FORWARD),
                dropped=("voice", "silent_speech"),
            ),
            _STALE,
            _FUTURE,
            _CORRUPT,
            _REST,
        ),
    }
)

SCENARIOS = tuple(_SCRIPTS)
_ALIASES = {
    "REST": "rest",
    "dropout": "dropouts",
    "faults": "fault_injection",
    "mixed": "fault_injection",
    "stress": "fault_injection",
}


def _normalise_scenario(scenario: str) -> str:
    if not isinstance(scenario, str) or not scenario.strip():
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    name = scenario.strip().lower().replace("-", "_")
    name = "rest" if name == "rest" else _ALIASES.get(scenario.strip(), _ALIASES.get(name, name))
    if name not in _SCRIPTS:
        raise ValueError(f"unknown scenario {scenario!r}; choose one of {SCENARIOS}")
    return name


def _command(value: Command | str) -> Command:
    try:
        return value if isinstance(value, Command) else Command(str(value).upper())
    except ValueError as exc:
        raise ValueError(f"unknown simulated intent command: {value}") from exc


def _stop_probabilities() -> dict[Command, float]:
    return {command: float(command is Command.STOP) for command in Command}


def _probabilities(command: Command, confidence: float, noisy: bool, rng: random.Random):
    if command is Command.STOP:
        return _stop_probabilities()
    probabilities = {candidate: 0.0 for candidate in Command}
    probabilities[command] = confidence
    remainder = 1.0 - confidence
    if not noisy:
        # Ambiguity resolves towards REST/STOP, never towards another movement.
        probabilities[Command.STOP] = remainder
        return probabilities

    # Seed-controlled decoder noise spreads only the uncertain mass over the other labels.
    # ChannelReading performs final normalization; low quality independently makes it rejectable.
    others = tuple(candidate for candidate in Command if candidate is not command)
    weights = {candidate: rng.uniform(0.05, 1.0) for candidate in others}
    total = sum(weights.values())
    for candidate in others:
        probabilities[candidate] = remainder * weights[candidate] / total
    return probabilities


class SimulatedIntentSources:
    """Stateful deterministic scenario player used by both tests and the ROS adapter.

    ``sequence`` is global across channels and remains monotonic when ``loop=True``.  At finite
    exhaustion :meth:`next_readings` returns an empty dictionary.  Call :meth:`stop_readings` to
    obtain fresh, explicit STOP readings for every channel; this also finishes the player.
    """

    def __init__(self, scenario: str = "agreement", *, seed: int = 0, loop: bool = False) -> None:
        self.scenario = _normalise_scenario(scenario)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError("seed must be an integer")
        if not isinstance(loop, bool):
            raise TypeError("loop must be boolean")
        self.seed = seed
        self.loop = loop
        self._script = _SCRIPTS[self.scenario]
        self._rng = random.Random(seed)
        self._position = 0
        self._sequence = 0
        self._cycle = 0
        self._finished = False

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def next_sequence(self) -> int:
        return self._sequence

    @property
    def cycle(self) -> int:
        return self._cycle

    def reset(self) -> None:
        """Restore the initial state, including sequence numbers and random draws."""

        self._rng = random.Random(self.seed)
        self._position = 0
        self._sequence = 0
        self._cycle = 0
        self._finished = False

    def next_readings(self, now: float | None = None) -> Readings:
        """Advance one scripted instant; ``None`` values deliberately publish nothing."""

        if self._finished:
            return {}
        wall_now = time.time() if now is None else now
        if isinstance(wall_now, bool) or not isinstance(wall_now, (int, float)):
            raise TypeError("now must be a finite number")
        wall_now = float(wall_now)
        if not math.isfinite(wall_now):
            raise ValueError("now must be a finite number")

        if self._position >= len(self._script):
            if not self.loop:
                self._finished = True
                return {}
            self._position = 0
            self._cycle += 1
            # Every cycle has exactly the same fault/noise trace; only sequence and supplied time
            # advance.  This makes loop soak tests reproducible without regressive sequences.
            self._rng = random.Random(self.seed)

        event = self._script[self._position]
        self._position += 1
        sequence = self._sequence
        self._sequence += 1
        readings: Readings = {}
        for channel in CHANNEL_NAMES:
            if channel in event.dropped:
                readings[channel] = None
                continue
            command = _command(event.commands[channel])
            corrupt = event.corrupt
            probabilities = (
                _stop_probabilities()
                if corrupt
                else _probabilities(command, event.confidence, event.noise, self._rng)
            )
            if event.noise:
                # A small deterministic quality variation is useful for threshold-boundary tests,
                # but always stays below FusionConfig's default minimum quality.
                quality = max(0.0, event.quality + self._rng.uniform(-0.05, 0.05))
            else:
                quality = event.quality
            readings[channel] = ChannelReading(
                channel=channel,
                probabilities=probabilities,
                created_at=wall_now + event.timestamp_offset_s,
                sequence=sequence,
                quality=quality,
                valid=not corrupt,
                source_id=f"simulated-{channel}",
                calibration_id=f"simulation-seed-{self.seed}",
                metadata={
                    "simulated": True,
                    "scenario": self.scenario,
                    "phase": event.phase,
                    "cycle": self._cycle,
                    "dropout": False,
                    "fault": event.phase if event.phase in {
                        "noise", "stale", "future", "corrupt"
                    } or event.dropped else None,
                    "reason": "corrupt_frame" if corrupt else "simulated_reading",
                },
            )
        return readings

    def stop_readings(self, now: float | None = None, *, reason: str = "end_of_scenario") -> Readings:
        """Return explicit STOP on all channels, with fresh timestamps and a new sequence."""

        wall_now = time.time() if now is None else now
        if isinstance(wall_now, bool) or not isinstance(wall_now, (int, float)):
            raise TypeError("now must be a finite number")
        wall_now = float(wall_now)
        if not math.isfinite(wall_now):
            raise ValueError("now must be a finite number")
        sequence = self._sequence
        self._sequence += 1
        self._finished = True
        return {
            channel: ChannelReading(
                channel=channel,
                probabilities=_stop_probabilities(),
                created_at=wall_now,
                sequence=sequence,
                quality=1.0,
                valid=True,
                source_id=f"simulated-{channel}",
                calibration_id=f"simulation-seed-{self.seed}",
                metadata={
                    "simulated": True,
                    "scenario": self.scenario,
                    "phase": "rest",
                    "reason": reason,
                    "explicit_stop": True,
                },
            )
            for channel in CHANNEL_NAMES
        }


def generate_scenario(
    scenario: str = "agreement",
    *,
    seed: int = 0,
    start_time: float = 0.0,
    period_seconds: float = 0.5,
    loop: bool = False,
) -> Iterator[Readings]:
    """Yield deterministic scenario steps without sleeping or requiring ROS/Gazebo.

    With ``loop=False`` the iterator has a finite length.  With ``loop=True`` it is intentionally
    unbounded; callers can use ``itertools.islice`` for a fixed soak-test duration.
    """

    if isinstance(start_time, bool) or not isinstance(start_time, (int, float)):
        raise TypeError("start_time must be a finite number")
    if not math.isfinite(start_time):
        raise ValueError("start_time must be a finite number")
    if isinstance(period_seconds, bool) or not isinstance(period_seconds, (int, float)):
        raise TypeError("period_seconds must be a finite positive number")
    if not math.isfinite(period_seconds) or period_seconds <= 0.0:
        raise ValueError("period_seconds must be a finite positive number")

    source = SimulatedIntentSources(scenario, seed=seed, loop=loop)
    step = 0
    while not source.finished:
        readings = source.next_readings(float(start_time) + step * float(period_seconds))
        if not readings:
            break
        yield readings
        step += 1
