import json
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest

from neurosafe import voice_input
from neurosafe.intent_channels import COMMAND_ORDER, ChannelReading
from neurosafe.models import Command
from neurosafe.voice_input import (
    CommandVocabulary,
    SimulatedSpeechRecognizer,
    SimulatedUtterance,
    SpeechRecognizer,
    VoskSpeechRecognizer,
    safe_voice_reading,
)


@pytest.mark.parametrize(
    ("phrase", "command"),
    [
        ("turn left", Command.LEFT),
        ("يسار", Command.LEFT),
        ("go right", Command.RIGHT),
        ("اِتَّجِهْ يَمِينًا", Command.RIGHT),
        ("move forward", Command.FORWARD),
        ("تقدم للأمام", Command.FORWARD),
        ("reverse", Command.BACK),
        ("ارجع للخلف", Command.BACK),
        ("halt", Command.STOP),
        ("توقف فورًا", Command.STOP),
    ],
)
def test_arabic_english_vocabulary_covers_all_five_commands(phrase, command):
    assert CommandVocabulary().match(phrase) is command


def test_vocabulary_rejects_unknown_ambiguous_and_embedded_non_commands():
    vocabulary = CommandVocabulary()
    assert vocabulary.match("") is None
    assert vocabulary.match("dance") is None
    assert vocabulary.match("left then right") is None
    assert vocabulary.match("do not turn left") is None
    assert vocabulary.match("لا تتقدم") is None
    assert vocabulary.match("fright") is None
    assert len(set(COMMAND_ORDER)) == 5


def test_vocabulary_validates_coverage_and_collisions():
    with pytest.raises(ValueError, match="missing commands"):
        CommandVocabulary({Command.LEFT: ["left"]})
    aliases = {command: [command.value.lower()] for command in COMMAND_ORDER}
    aliases[Command.RIGHT] = ["left"]
    with pytest.raises(ValueError, match="multiple commands"):
        CommandVocabulary(aliases)


def test_simulated_recognizer_emits_complete_timestamped_channel_reading():
    recognizer = SimulatedSpeechRecognizer([Command.LEFT], clock=lambda: 123.25)
    reading = recognizer.recognize()

    assert isinstance(reading, ChannelReading)
    assert reading.channel == "voice"
    assert reading.valid
    assert reading.created_at == 123.25
    assert reading.sequence == 0
    assert reading.quality == pytest.approx(0.95)
    assert reading.source_id == "simulated-voice"
    assert reading.calibration_id == "simulated-v1"
    assert reading.probabilities[Command.LEFT] == pytest.approx(0.95)
    assert reading.probabilities[Command.STOP] == pytest.approx(0.05)
    assert sum(reading.probabilities.values()) == pytest.approx(1.0)
    assert set(reading.probabilities) == set(COMMAND_ORDER)
    assert ChannelReading.from_json(reading.to_json(), now=123.25) == reading


def test_simulation_is_deterministic_and_exhaustion_is_permanent_safe_silence():
    script = ["left", None, "قف"]
    first = SimulatedSpeechRecognizer(script, clock=lambda: 8.0)
    second = SimulatedSpeechRecognizer(script, clock=lambda: 8.0)
    assert [first.recognize().to_payload() for _ in range(6)] == [
        second.recognize().to_payload() for _ in range(6)
    ]

    exhausted = SimulatedSpeechRecognizer(["right"], clock=lambda: 8.0)
    assert exhausted.recognize().probabilities[Command.RIGHT] > 0
    silence_one = exhausted.recognize()
    silence_two = exhausted.recognize()
    for sequence, reading in enumerate((silence_one, silence_two), start=1):
        assert reading.sequence == sequence
        assert not reading.valid
        assert reading.quality == 0
        assert reading.metadata["reason"] == "no_speech"
        assert reading.probabilities[Command.STOP] == 1
        assert (
            sum(
                probability
                for command, probability in reading.probabilities.items()
                if command is not Command.STOP
            )
            == 0
        )


@pytest.mark.parametrize(
    "utterance",
    [None, "", SimulatedUtterance("left", speech_detected=False)],
)
def test_no_speech_never_emits_motion(utterance):
    reading = SimulatedSpeechRecognizer(clock=lambda: 10.0).recognize(utterance)
    assert not reading.valid
    assert reading.quality == 0
    assert reading.probabilities[Command.STOP] == 1
    assert reading.metadata["reason"] == "no_speech"


def test_low_confidence_and_excess_noise_reject_motion():
    recognizer = SimulatedSpeechRecognizer(clock=lambda: 10.0)
    low_confidence = recognizer.recognize("forward", confidence=0.2)
    noisy = recognizer.recognize("forward", confidence=0.99, noise_level=0.95)

    assert not low_confidence.valid
    assert low_confidence.metadata["reason"] == "low_confidence"
    assert low_confidence.probabilities[Command.STOP] == 1
    assert low_confidence.quality == pytest.approx(0.2)
    assert not noisy.valid
    assert noisy.metadata["reason"] == "excessive_noise"
    assert noisy.probabilities[Command.STOP] == 1
    assert noisy.quality < 0.1


def test_moderate_noise_organically_reduces_quality_and_motion_probability():
    recognizer = SimulatedSpeechRecognizer(clock=lambda: 10.0)
    clear = recognizer.recognize("left", confidence=0.95, noise_level=0.0)
    noisy = recognizer.recognize("left", confidence=0.95, noise_level=0.3)

    assert clear.valid and noisy.valid
    assert noisy.quality < clear.quality
    assert noisy.probabilities[Command.LEFT] < clear.probabilities[Command.LEFT]
    assert noisy.probabilities[Command.STOP] > clear.probabilities[Command.STOP]


def test_unknown_speech_and_bad_observations_fail_closed_with_monotonic_sequences():
    recognizer = SimulatedSpeechRecognizer(clock=lambda: 10.0)
    unknown = recognizer.recognize("please dance")
    malformed = recognizer.recognize("left", confidence=float("nan"))
    assert unknown.metadata["reason"] == "unknown_or_ambiguous_command"
    assert malformed.metadata["reason"].startswith("simulation_error:")
    assert (unknown.sequence, malformed.sequence) == (0, 1)
    for reading in (unknown, malformed):
        assert not reading.valid
        assert reading.probabilities[Command.STOP] == 1


def test_safe_voice_reading_round_trip_has_provenance():
    reading = safe_voice_reading(
        "test_error",
        sequence=4,
        created_at=50.0,
        source_id="unit-test",
        calibration_id="calibration-a",
    )
    payload = json.loads(reading.to_json())
    assert payload["channel"] == "voice"
    assert payload["sequence"] == 4
    assert payload["source_id"] == "unit-test"
    assert payload["calibration_id"] == "calibration-a"
    assert payload["quality"] == 0
    assert not payload["valid"]
    assert payload["metadata"]["reason"] == "test_error"


def test_recognizer_is_abstract_and_optional_dependencies_load_only_for_real_mode(monkeypatch):
    with pytest.raises(TypeError):
        SpeechRecognizer()
    imported = []

    def missing_dependency(name):
        imported.append(name)
        raise ImportError(name)

    monkeypatch.setattr(voice_input, "import_module", missing_dependency)
    # Constructing the deterministic recognizer does not request either optional package.
    SimulatedSpeechRecognizer()
    assert imported == []
    with pytest.raises(RuntimeError, match="vosk.*sounddevice"):
        VoskSpeechRecognizer("local-model")
    assert imported == ["vosk"]


def test_vosk_acquisition_exception_returns_safe_reading_without_microphone_test(monkeypatch):
    fake_vosk = SimpleNamespace(Model=lambda path: object(), KaldiRecognizer=object)
    monkeypatch.setattr(
        voice_input,
        "import_module",
        lambda name: fake_vosk if name == "vosk" else SimpleNamespace(),
    )
    recognizer = VoskSpeechRecognizer("local-model", clock=lambda: 99.0)

    def fail_capture():
        raise OSError("simulated acquisition failure")

    monkeypatch.setattr(recognizer, "_capture", fail_capture)
    reading = recognizer.recognize()
    assert not reading.valid
    assert reading.created_at == 99.0
    assert reading.quality == 0
    assert reading.probabilities[Command.STOP] == 1
    assert reading.metadata["reason"] == "acquisition_error:OSError"


def test_vosk_result_without_word_confidence_abstains():
    assert VoskSpeechRecognizer._parse_result({"text": "left", "result": []}) == ("left", 0.0)
    assert VoskSpeechRecognizer._parse_result(
        {"text": "left", "result": [{"word": "left", "conf": 0.8}]}
    ) == ("left", 0.8)


def test_voice_config_defaults_to_simulation_with_empty_script():
    config = json.loads(
        (Path(__file__).parents[1] / "config" / "voice.json").read_text(encoding="utf-8")
    )
    assert config["mode"] == "simulated"
    assert config["script"] == []
    assert config["model_path"] == ""


@pytest.mark.parametrize("amplitude", [5000, 0])
def test_vosk_energy_gate_and_closed_grammar_with_fake_audio(monkeypatch, amplitude):
    """Exercise the adapter with fake PCM only; this is not a physical microphone test."""

    class FakeRecognizer:
        def __init__(self, model, sample_rate):
            self.model = model
            self.sample_rate = sample_rate

        def SetWords(self, enabled):
            self.words_enabled = enabled

        def SetGrammar(self, grammar):
            self.grammar = json.loads(grammar)
            # Older Vosk releases implicitly return None on success.

        def AcceptWaveform(self, data):
            return bool(data)

        def Result(self):
            return json.dumps({"text": "left", "result": [{"word": "left", "conf": 0.9}]})

        def FinalResult(self):
            return self.Result()

    class FakeInputStream:
        def __init__(self, **settings):
            pcm = array("h", [amplitude] * settings["blocksize"])
            settings["callback"](pcm, len(pcm), None, None)

        def __enter__(self):
            return self

        def __exit__(self, *exception):
            return False

    fake_vosk = SimpleNamespace(Model=lambda path: object(), KaldiRecognizer=FakeRecognizer)
    fake_sounddevice = SimpleNamespace(RawInputStream=FakeInputStream)
    monkeypatch.setattr(
        voice_input,
        "import_module",
        lambda name: fake_vosk if name == "vosk" else fake_sounddevice,
    )
    monkeypatch.setattr(voice_input, "monotonic", lambda: 0.0)
    reading = VoskSpeechRecognizer("local-model", clock=lambda: 20.0).recognize()

    if amplitude:
        assert reading.valid
        assert reading.probabilities[Command.LEFT] == pytest.approx(0.9)
        assert reading.source_id == "vosk-local"
        assert reading.metadata["engine"] == "vosk_local"
    else:
        # Even a decoder hypothesis is rejected when the independent PCM energy gate sees silence.
        assert not reading.valid
        assert reading.metadata["reason"] == "no_speech"
        assert reading.probabilities[Command.STOP] == 1
