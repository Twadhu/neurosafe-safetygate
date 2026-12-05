"""Short microphone clips transcribed locally. The model is loaded on first use."""

import io
import os
import threading

_model = None
_lock = threading.Lock()
VOCABULARY = {
    "vi": "Bộ phận cơ thể: bàn tay, ngón trỏ, cánh tay, đầu gối, chân. Trái, phải. "
          "Các động từ: nâng, hạ, gập, duỗi, nắm, mở.",
    "ar": "أجزاء الجسم: اليد، الذراع، السبابة، المرفق، الركبة، الساق. اليسرى، اليمنى.",
    "en": "Body movements. Left, right, hand, fingers, elbow, arm, knee, leg.",
}


def load_model():
    global _model
    with _lock:
        if _model is None:
            try:
                from faster_whisper import WhisperModel

                _model = WhisperModel(
                    os.environ.get("NEUROSAFE_WHISPER_MODEL", "small"),
                    device="cpu", compute_type="int8",
                )
            except Exception as exc:
                raise RuntimeError("Could not load the local Whisper model.") from exc
        return _model


def transcribe(clip, language):
    if language not in VOCABULARY:
        raise ValueError("Select Arabic, English or Vietnamese")
    try:
        from faster_whisper.audio import decode_audio
    except ImportError as exc:
        raise RuntimeError("Install the optional NeuroSafe voice dependencies.") from exc
    try:
        samples = decode_audio(io.BytesIO(clip), sampling_rate=16000)
    except Exception as exc:
        raise ValueError("Could not decode the audio.") from exc
    if not 1600 <= len(samples) <= 16000 * 16:
        raise ValueError("Record between 0.1 and 16 seconds.")
    model = load_model()
    with _lock:
        try:
            segments, _ = model.transcribe(
                samples, language=language, beam_size=3, initial_prompt=VOCABULARY[language],
                vad_filter=True, condition_on_previous_text=False,
            )
            return " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:
            raise RuntimeError("Could not transcribe with the local Whisper model.") from exc
