"""Offline voice-command input with a deterministic simulation and optional Vosk capture.

No audio leaves the machine.  Importing this module does not import Vosk or sounddevice; those
packages and a local Vosk model are needed only when :class:`VoskSpeechRecognizer` is constructed.
Every recognizer returns the common ``ChannelReading`` schema.  Silence, ambiguous speech, poor
audio, and recognizer failures produce an invalid, zero-quality STOP reading rather than motion.
"""

from __future__ import annotations

import json
import math
import queue
import unicodedata
from abc import ABC, abstractmethod
from array import array
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from time import monotonic, time
from typing import Any

from .intent_channels import COMMAND_ORDER, ChannelReading
from .models import Command


def _unit_interval(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite number in [0, 1]")
    result = float(value)
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise ValueError(f"{name} must be a finite number in [0, 1]")
    return result


def _normalise_text(text: str) -> str:
    """Normalize Latin case and common Arabic variants without cloud/language services."""

    decomposed = unicodedata.normalize("NFKD", text.casefold())
    letters: list[str] = []
    for character in decomposed:
        if unicodedata.category(character).startswith("M") or character == "ـ":
            continue
        character = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"}.get(character, character)
        letters.append(character if character.isalnum() else " ")
    return " ".join("".join(letters).split())


class CommandVocabulary:
    """Closed Arabic/English vocabulary for LEFT, RIGHT, FORWARD, BACK, and STOP.

    Matching is deliberately closed-vocabulary.  A transcript containing two different commands
    is ambiguous and returns ``None``; it never selects whichever command happened to appear last.
    Custom aliases may be supplied, but all five commands must remain represented.
    """

    DEFAULT_ALIASES: Mapping[Command, tuple[str, ...]] = {
        Command.LEFT: (
            "left",
            "turn left",
            "go left",
            "move left",
            "يسار",
            "لليسار",
            "إلى اليسار",
            "اتجه يسارا",
            "انعطف يسارا",
        ),
        Command.RIGHT: (
            "right",
            "turn right",
            "go right",
            "move right",
            "يمين",
            "لليمين",
            "إلى اليمين",
            "اتجه يمينا",
            "انعطف يمينا",
        ),
        Command.FORWARD: (
            "forward",
            "move forward",
            "go forward",
            "straight ahead",
            "أمام",
            "للأمام",
            "إلى الأمام",
            "تقدم",
            "تقدم للأمام",
            "اذهب إلى الأمام",
        ),
        Command.BACK: (
            "back",
            "backward",
            "backwards",
            "move back",
            "go back",
            "reverse",
            "خلف",
            "للخلف",
            "إلى الخلف",
            "تراجع",
            "ارجع للخلف",
        ),
        Command.STOP: (
            "stop",
            "halt",
            "emergency stop",
            "قف",
            "توقف",
            "إيقاف",
            "توقف فورا",
        ),
    }

    def __init__(self, aliases: Mapping[Command | str, Iterable[str]] | None = None) -> None:
        supplied = self.DEFAULT_ALIASES if aliases is None else aliases
        converted: dict[Command, tuple[str, ...]] = {}
        owners: dict[str, Command] = {}
        for raw_command, raw_aliases in supplied.items():
            command = raw_command if isinstance(raw_command, Command) else Command(str(raw_command))
            if command in converted:
                raise ValueError(f"duplicate vocabulary command: {command.value}")
            if isinstance(raw_aliases, (str, bytes)):
                raise TypeError("command aliases must be an iterable of phrases, not a string")
            normalised = tuple(
                dict.fromkeys(
                    phrase
                    for raw_phrase in raw_aliases
                    if isinstance(raw_phrase, str)
                    for phrase in (_normalise_text(raw_phrase),)
                    if phrase
                )
            )
            if not normalised:
                raise ValueError(f"{command.value} needs at least one non-empty phrase")
            for phrase in normalised:
                if phrase in owners and owners[phrase] != command:
                    raise ValueError(f"phrase is assigned to multiple commands: {phrase}")
                owners[phrase] = command
            converted[command] = normalised
        missing = [command.value for command in COMMAND_ORDER if command not in converted]
        if missing:
            raise ValueError(f"vocabulary is missing commands: {', '.join(missing)}")
        self._aliases = converted
        self._exact = owners
        # Longest first prevents a short alias from hiding a multi-word alias.
        self._phrases = tuple(sorted(owners, key=lambda phrase: (-len(phrase), phrase)))

    @property
    def grammar(self) -> list[str]:
        """Phrases suitable for Vosk's local closed-grammar recognizer."""

        return list(self._phrases)

    def aliases(self, command: Command | str) -> tuple[str, ...]:
        selected = command if isinstance(command, Command) else Command(str(command))
        return self._aliases[selected]

    def match(self, transcript: object) -> Command | None:
        if not isinstance(transcript, str):
            return None
        normalised = _normalise_text(transcript)
        if not normalised:
            return None
        # Exact closed-grammar matching avoids turning negations such as "do not turn left"
        # into motion merely because they contain a known phrase.
        return self._exact.get(normalised)


def safe_voice_reading(
    reason: str,
    *,
    sequence: int = 0,
    created_at: float | None = None,
    source_id: str = "voice",
    calibration_id: str | None = None,
    metadata: Mapping[str, object] | None = None,
) -> ChannelReading:
    """Build the single safe fallback used for silence and all acquisition failures."""

    details = dict(metadata or {})
    details["reason"] = str(reason) or "voice_input_unavailable"
    return ChannelReading(
        channel="voice",
        probabilities={Command.STOP: 1.0},
        created_at=time() if created_at is None else created_at,
        sequence=sequence,
        quality=0.0,
        valid=False,
        source_id=source_id,
        calibration_id=calibration_id,
        metadata=details,
    )


class SpeechRecognizer(ABC):
    """Abstract source of timestamped, quality-scored voice ``ChannelReading`` objects."""

    def __init__(
        self,
        *,
        vocabulary: CommandVocabulary | None = None,
        source_id: str = "voice",
        calibration_id: str | None = None,
        minimum_confidence: float = 0.70,
        maximum_noise_level: float = 0.70,
        minimum_quality: float = 0.25,
        clock: Callable[[], float] = time,
    ) -> None:
        if vocabulary is not None and not isinstance(vocabulary, CommandVocabulary):
            raise TypeError("vocabulary must be a CommandVocabulary")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id must be a non-empty string")
        if calibration_id is not None and not isinstance(calibration_id, str):
            raise TypeError("calibration_id must be a string or None")
        self.vocabulary = vocabulary or CommandVocabulary()
        self.source_id = source_id
        self.calibration_id = calibration_id
        self.minimum_confidence = _unit_interval(minimum_confidence, "minimum_confidence")
        self.maximum_noise_level = _unit_interval(maximum_noise_level, "maximum_noise_level")
        self.minimum_quality = _unit_interval(minimum_quality, "minimum_quality")
        if not callable(clock):
            raise TypeError("clock must be callable")
        self._clock = clock
        self._sequence = 0

    @abstractmethod
    def recognize(self) -> ChannelReading:
        """Capture or replay one utterance; absence of speech must not produce motion."""

    def listen(self) -> ChannelReading:
        """Alias for callers that describe acquisition as listening rather than recognition."""

        return self.recognize()

    def close(self) -> None:
        """Release optional resources; stateless recognizers have nothing to release."""

        return

    def _timestamp(self, now: float | None) -> float:
        return self._clock() if now is None else now

    def _failure(
        self,
        reason: str,
        *,
        now: float | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> ChannelReading:
        reading = safe_voice_reading(
            reason,
            sequence=self._sequence,
            created_at=self._timestamp(now),
            source_id=self.source_id,
            calibration_id=self.calibration_id,
            metadata={"recognizer": type(self).__name__, **dict(metadata or {})},
        )
        self._sequence += 1
        return reading

    def _reading(
        self,
        transcript: str | Command | None,
        confidence: object,
        noise_level: object,
        *,
        speech_detected: bool,
        now: float | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> ChannelReading:
        confidence_value = _unit_interval(confidence, "confidence")
        noise_value = _unit_interval(noise_level, "noise_level")
        text = transcript.value if isinstance(transcript, Command) else transcript
        if text is not None and not isinstance(text, str):
            return self._failure("invalid_transcript", now=now)
        text = text or ""
        command = self.vocabulary.match(text) if speech_detected else None
        quality = confidence_value * (1.0 - noise_value) if speech_detected else 0.0
        details: dict[str, object] = {
            "recognizer": type(self).__name__,
            "transcript": text,
            "confidence": confidence_value,
            "noise_level": noise_value,
            "speech_detected": bool(speech_detected),
            **dict(metadata or {}),
        }

        reason = "recognized"
        if not speech_detected or not text.strip():
            reason = "no_speech"
        elif command is None:
            reason = "unknown_or_ambiguous_command"
        elif confidence_value < self.minimum_confidence:
            reason = "low_confidence"
        elif noise_value > self.maximum_noise_level:
            reason = "excessive_noise"
        elif quality < self.minimum_quality:
            reason = "low_quality"

        if reason != "recognized":
            # Preserve measured quality for diagnostics except when there was no speech at all.
            reading = self._failure(reason, now=now, metadata=details)
            if reason != "no_speech" and quality > 0.0:
                reading = ChannelReading(
                    channel="voice",
                    probabilities={Command.STOP: 1.0},
                    created_at=reading.created_at,
                    sequence=reading.sequence,
                    quality=quality,
                    valid=False,
                    source_id=self.source_id,
                    calibration_id=self.calibration_id,
                    metadata=reading.metadata,
                )
            return reading

        assert command is not None  # Narrowed by the reason checks above.
        # Uncertainty is assigned to STOP/abstention, never redistributed into other motions.
        probabilities = {candidate: 0.0 for candidate in COMMAND_ORDER}
        probabilities[Command.STOP] = 1.0 if command is Command.STOP else 1.0 - quality
        probabilities[command] = 1.0 if command is Command.STOP else quality
        reading = ChannelReading(
            channel="voice",
            probabilities=probabilities,
            created_at=self._timestamp(now),
            sequence=self._sequence,
            quality=quality,
            valid=True,
            source_id=self.source_id,
            calibration_id=self.calibration_id,
            metadata={**details, "reason": reason},
        )
        self._sequence += 1
        return reading


@dataclass(frozen=True)
class SimulatedUtterance:
    """One scripted observation; ``text=None`` or ``speech_detected=False`` means silence."""

    text: str | Command | None
    confidence: float = 0.95
    noise_level: float = 0.0
    speech_detected: bool = True


_UNSET = object()


class SimulatedSpeechRecognizer(SpeechRecognizer):
    """Deterministic scripted recognizer; an exhausted script remains silent forever."""

    def __init__(
        self,
        script: Iterable[SimulatedUtterance | Mapping[str, object] | Command | str | None]
        | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("source_id", "simulated-voice")
        kwargs.setdefault("calibration_id", "simulated-v1")
        super().__init__(**kwargs)
        if script is None:
            entries: Iterable[object] = ()
        elif isinstance(script, (str, Command, SimulatedUtterance, Mapping)):
            entries = (script,)
        else:
            entries = script
        self._script = deque(self._coerce(item) for item in entries)

    @staticmethod
    def _coerce(
        item: SimulatedUtterance | Mapping[str, object] | Command | str | None,
    ) -> SimulatedUtterance:
        if isinstance(item, SimulatedUtterance):
            return item
        if isinstance(item, Mapping):
            allowed = {"text", "confidence", "noise_level", "speech_detected"}
            if not set(item) <= allowed:
                raise ValueError("unknown simulated utterance field")
            return SimulatedUtterance(**dict(item))  # type: ignore[arg-type]
        if item is None:
            return SimulatedUtterance(None, confidence=0.0, speech_detected=False)
        if isinstance(item, (str, Command)):
            return SimulatedUtterance(item)
        raise ValueError("script entries must be phrases, commands, mappings, or None")

    def recognize(
        self,
        utterance: SimulatedUtterance
        | Mapping[str, object]
        | Command
        | str
        | None
        | object = _UNSET,
        *,
        confidence: float | None = None,
        noise_level: float | None = None,
        now: float | None = None,
    ) -> ChannelReading:
        """Replay the next script entry, or recognize an explicitly supplied test utterance."""

        try:
            if utterance is _UNSET:
                observation = (
                    self._script.popleft()
                    if self._script
                    else SimulatedUtterance(None, confidence=0.0, speech_detected=False)
                )
            else:
                observation = self._coerce(utterance)  # type: ignore[arg-type]
            if confidence is not None:
                observation = SimulatedUtterance(
                    observation.text,
                    confidence,
                    observation.noise_level,
                    observation.speech_detected,
                )
            if noise_level is not None:
                observation = SimulatedUtterance(
                    observation.text,
                    observation.confidence,
                    noise_level,
                    observation.speech_detected,
                )
            speech = bool(observation.speech_detected and observation.text is not None)
            return self._reading(
                observation.text,
                observation.confidence if speech else 0.0,
                observation.noise_level,
                speech_detected=speech,
                now=now,
            )
        except (TypeError, ValueError, OverflowError) as exc:
            # Invalid scripted observations follow the same fail-closed contract as acquisition.
            return self._failure(f"simulation_error:{type(exc).__name__}", now=now)


@dataclass(frozen=True)
class _Transcription:
    text: str
    confidence: float
    noise_level: float
    speech_detected: bool
    metadata: Mapping[str, object]


class VoskSpeechRecognizer(SpeechRecognizer):
    """One-shot local microphone recognition using optional ``vosk`` and ``sounddevice``.

    Construction loads a local model but does not claim or require a network service.  Each call
    captures at most ``record_seconds``.  No microphone access occurs in simulated mode or at
    module import time.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        sample_rate: int = 16000,
        record_seconds: float = 4.0,
        end_silence_seconds: float = 0.65,
        frame_duration_ms: int = 40,
        speech_rms_threshold: float = 0.008,
        device: str | int | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("source_id", "vosk-local")
        super().__init__(**kwargs)
        if not str(model_path).strip():
            raise ValueError("model_path is required for real voice input")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError("sample_rate must be a positive integer")
        if not math.isfinite(record_seconds) or record_seconds <= 0:
            raise ValueError("record_seconds must be finite and positive")
        if not math.isfinite(end_silence_seconds) or end_silence_seconds <= 0:
            raise ValueError("end_silence_seconds must be finite and positive")
        if isinstance(frame_duration_ms, bool) or not isinstance(frame_duration_ms, int):
            raise TypeError("frame_duration_ms must be a positive integer")
        if not 1 <= frame_duration_ms <= 1000:
            raise ValueError("frame_duration_ms must be in [1, 1000]")
        self.speech_rms_threshold = _unit_interval(speech_rms_threshold, "speech_rms_threshold")
        if self.speech_rms_threshold <= 0.0:
            raise ValueError("speech_rms_threshold must be positive")
        self.sample_rate = sample_rate
        self.record_seconds = float(record_seconds)
        self.end_silence_seconds = float(end_silence_seconds)
        self.blocksize = sample_rate * frame_duration_ms // 1000
        self.device = device

        try:
            vosk = import_module("vosk")
            sounddevice = import_module("sounddevice")
        except ImportError as exc:
            raise RuntimeError(
                "Real voice input requires optional local packages 'vosk' and 'sounddevice' "
                "(and a Vosk model); simulated mode needs neither."
            ) from exc
        self._sounddevice = sounddevice
        self._model = vosk.Model(str(model_path))
        self._recognizer_type = vosk.KaldiRecognizer

    @staticmethod
    def _audio_level(data: bytes) -> tuple[float, float, int]:
        samples = array("h")
        samples.frombytes(data)
        if len(data) != 2 * len(samples):
            raise ValueError("microphone returned a partial int16 sample")
        if not samples:
            return 0.0, 0.0, 0
        square_sum = sum(float(sample) * float(sample) for sample in samples)
        rms = math.sqrt(square_sum / len(samples)) / 32768.0
        clipped = sum(abs(sample) >= 32700 for sample in samples) / len(samples)
        return min(1.0, rms), min(1.0, clipped), len(samples)

    @staticmethod
    def _parse_result(payload: object) -> tuple[str, float]:
        if not isinstance(payload, dict):
            raise TypeError("Vosk result is not an object")
        text = payload.get("text", "")
        if not isinstance(text, str):
            raise TypeError("Vosk transcript is not text")
        confidences: list[float] = []
        words = payload.get("result", [])
        if not isinstance(words, list):
            raise TypeError("Vosk word results are not a list")
        for word in words:
            if not isinstance(word, dict) or "conf" not in word:
                continue
            confidence = word["conf"]
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                raise TypeError("Vosk word confidence is not numeric")
            if not math.isfinite(confidence):
                raise ValueError("Vosk word confidence is not finite")
            confidences.append(min(1.0, max(0.0, float(confidence))))
        # Missing word confidence is abstention, not an implicit confidence of one.
        confidence_value = min(confidences) if confidences else 0.0
        if "[unk]" in text.casefold():
            confidence_value = 0.0
        return text, confidence_value

    def _capture(self) -> _Transcription:
        frames: queue.Queue[bytes] = queue.Queue(maxsize=128)
        callback_errors: list[str] = []

        def callback(indata: object, frames_count: int, time_info: object, status: object) -> None:
            del frames_count, time_info
            try:
                if status:
                    callback_errors.append(str(status))
                frames.put_nowait(bytes(indata))  # type: ignore[arg-type]
            except Exception as exc:  # noqa: BLE001 - never raise through sounddevice's C callback
                callback_errors.append(type(exc).__name__)

        recognizer = self._recognizer_type(self._model, self.sample_rate)
        recognizer.SetWords(True)
        grammar = json.dumps([*self.vocabulary.grammar, "[unk]"], ensure_ascii=False)
        # Vosk releases differ: some return None on success, newer ones return a boolean.
        if recognizer.SetGrammar(grammar) is False:
            raise RuntimeError("Vosk rejected the closed command grammar")

        started = monotonic()
        speech_detected = False
        speech_levels: list[float] = []
        background_levels: list[float] = []
        clipped_levels: list[float] = []
        trailing_silence = 0.0
        payload: dict[str, object] = {}
        frames_seen = 0

        with self._sounddevice.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=self.blocksize,
            device=self.device,
            dtype="int16",
            channels=1,
            callback=callback,
        ):
            while monotonic() - started < self.record_seconds:
                try:
                    data = frames.get(timeout=0.1)
                except queue.Empty:
                    continue
                frames_seen += 1
                level, clipped, sample_count = self._audio_level(data)
                clipped_levels.append(clipped)
                duration = sample_count / self.sample_rate
                if level >= self.speech_rms_threshold:
                    speech_detected = True
                    speech_levels.append(level)
                    trailing_silence = 0.0
                else:
                    background_levels.append(level)
                    if speech_detected:
                        trailing_silence += duration

                if recognizer.AcceptWaveform(data):
                    candidate = json.loads(recognizer.Result())
                    if isinstance(candidate, dict) and candidate.get("text"):
                        payload = candidate
                        break
                if speech_detected and trailing_silence >= self.end_silence_seconds:
                    break

        if callback_errors:
            raise RuntimeError(f"microphone callback error: {callback_errors[0]}")
        if not payload:
            final = json.loads(recognizer.FinalResult())
            if not isinstance(final, dict):
                raise ValueError("Vosk final result is not an object")
            payload = final
        text, confidence = self._parse_result(payload)
        if not speech_detected:
            # Energy gating is independent of the decoder: decoded words in digital silence do not
            # become commands, and a quiet microphone fails closed rather than guessing motion.
            return _Transcription(
                text,
                0.0,
                1.0,
                False,
                {"frames": frames_seen, "engine": "vosk_local"},
            )

        mean_speech = sum(speech_levels) / len(speech_levels)
        mean_background = (
            sum(background_levels) / len(background_levels) if background_levels else 0.0
        )
        background_ratio = min(1.0, mean_background / max(mean_speech, 1e-12))
        clipping = max(clipped_levels, default=0.0)
        noise_level = max(background_ratio, min(1.0, clipping * 10.0))
        return _Transcription(
            text,
            confidence,
            noise_level,
            True,
            {
                "frames": frames_seen,
                "engine": "vosk_local",
                "speech_rms": mean_speech,
                "background_rms": mean_background,
                "clipped_fraction_max": clipping,
            },
        )

    def recognize(self) -> ChannelReading:
        try:
            result = self._capture()
            return self._reading(
                result.text,
                result.confidence,
                result.noise_level,
                speech_detected=result.speech_detected,
                metadata=result.metadata,
            )
        except Exception as exc:  # noqa: BLE001 - microphone/Vosk boundary must fail closed
            return self._failure(f"acquisition_error:{type(exc).__name__}")
