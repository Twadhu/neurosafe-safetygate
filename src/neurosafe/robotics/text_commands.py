"""Convert bounded text commands to the signals already used by Robotics Studio."""

from __future__ import annotations

import re
import unicodedata

from .signals import SignalEvent, SignalSequence, normalize_intent

_SIDES = {
    "LEFT": "يسار|ويسار|اليسار|واليسار|اليسرى|يسرى|الايسر|الشمال|شمال|left|trái",
    "RIGHT": "يمين|ويمين|اليمين|واليمين|اليمنى|يمنى|الايمن|right|phải",
    "BOTH": "اليدين|الذراعين|الاثنين|الاثنتين|كلتا|كلتي|كلا|معا|both|cả hai|hai bên",
}
_ACTIONS = {
    "OPEN": "افتح|افتحي|افتحها|فك القبضة|فكها|افرد الاصابع|open|release|mở|xòe",
    "CLOSE": "اقبض|اقبضها|قبض|ضم|ضمها|سكر|اغلق|clench|close|make a fist|nắm|khép",
    "PINCH": "اقرص|قرص|pinch|chụm ngón",
    "ARM_RAISE": "ارفع|ارفعي|ارفعها|ترفع|طلع|ارفعه|raise|lift|giơ|nâng",
    "ARM_LOWER": "انزل|انزلها|نزّل|نزلها|هبط|اهبط|اخفض|lower|hạ",
    "ELBOW_FLEX": "اثني|اثن|اثنيها|ثني|تثني|اطوي|bend|flex|gập|co",
    "ELBOW_EXTEND": "مد|مدها|افرد|straighten|extend|duỗi",
    "WRIST_ROTATE": "لف|دور|ادر|rotate|turn|xoay",
}
_DIRECTIONS = {
    "ARM_UP_FORWARD": "فوق وقدام|لفوق وقدام|اعلى وامام|up and forward|lên và ra trước",
    "ARM_REACH": "قدام|لقدام|الامام|للامام|امام|forward|ra trước",
    "ARM_BACK": "الخلف|للخلف|ورا|وورا|وراء|لورا|back|backward|ra sau",
    "ARM_SIDE": "للخارج|للجنب|للجانب|الى الجانب|outward|to the side|ra ngoài",
    "ARM_INWARD": "للداخل|الى الداخل|inward|vào trong",
    "ARM_RAISE": "فوق|لفوق|الاعلى|للاعلى|up|overhead|lên",
    "ARM_LOWER": "تحت|لتحت|الاسفل|للاسفل|down|downward|xuống",
}
_MOVE = "حرك|حرّكها|حركه|ودي|ضع|حط|move|bring|put|đưa|di chuyển"
_STOP = "توقف|وقف|قف|لا|لاتحرك|لا تحرك|ما ترفع|ما تنزل|not|stop|freeze|don't|do not|never|không được|không nên|dung lai"
_RESET = "ارجع لوضع البداية|ارجع الى وضع البداية|وضع البداية|reset|reset pose|về tư thế ban đầu"
_INFO = "لماذا|ليش|كيف احرك|كيف ارفع|ماذا يحدث|شفت|why|how to|how do|what happens|tại sao|tôi thấy"
_FINGERS = {
    "INDEX_FLEX": "السبابة|سبابة|index finger|ngón trỏ",
    "MIDDLE_FLEX": "الوسطى|والوسطى|وسطى|middle finger|ngón giữa",
    "RING_FLEX": "البنصر|بنصر|ring finger|ngón áp út",
    "PINKY_FLEX": "الخنصر|خنصر|pinky|little finger|ngón út",
    "THUMB_OPPOSE": "الابهام|ابهام|thumb|ngón cái",
}
_PHRASE_SEPARATOR = re.compile(
    r"(?<!\w)(?:and then|then|ثم|بعدها|وبعدين|بعدين|rồi|sau đó)(?!\w)|[;؛]", re.IGNORECASE
)


def _normalize(source: str) -> str:
    text = unicodedata.normalize("NFD", source.casefold()).replace("đ", "d")
    text = "".join(char for char in text if unicodedata.category(char) != "Mn")
    return " ".join(re.sub(r"[^\w]+", " ", text.replace("ى", "ي").replace("ة", "ه")).split())


def _matches(text: str, terms: str) -> bool:
    return any(f" {_normalize(word)} " in f" {text} " for word in terms.split("|"))


def _detected(text: str, choices: dict[str, str]) -> list[str]:
    return [key for key, terms in choices.items() if _matches(text, terms)]


def _side(text: str, previous: str | None) -> str:
    # Vietnamese “phải” as a modal before the verb means “must”, not “right”.
    vietnamese_modal = r"\bphai (?=(?:nang|gio|gap|ha|mo|dua|duoi|xoay|nam|khep)\b)"
    side_text = re.sub(vietnamese_modal, "", text)
    matches = _detected(side_text, _SIDES)
    if len(matches) > 1 or not matches and previous is None:
        raise ValueError("Specify one side (left/right/both) · حدّد اليمين أو اليسار أو الجهتين")
    if matches:
        return matches[0]
    assert previous is not None
    return previous


def _action(text: str, previous_side: str | None) -> tuple[str, str]:
    actions = _detected(re.sub(r"\bco the\b", "", text), _ACTIONS)
    directions = _detected(text, _DIRECTIONS)
    if len(actions) > 1:
        raise ValueError("Separate movements with “then” / «ثم»")
    action = actions[0] if actions else ""
    if directions and (action.startswith("ARM_") or not action and _matches(text, _MOVE)):
        if "ARM_UP_FORWARD" in directions:
            action = "ARM_UP_FORWARD"
        elif len(directions) == 1:
            action = directions[0]
        else:
            raise ValueError("Specify one direction for this step · حدّد اتجاهًا واحدًا للخطوة")
    if action == "WRIST_ROTATE" and "ARM_SIDE" in directions:
        action = "WRIST_ROTATE_OUT"
    if _matches(text, "قدم|قدميك|ساق|ساقك|رجل|ركبة|foot|feet|leg|knee|chân|đầu gối"):
        raise ValueError("This 3D rig models arms and hands · المحاكي يدعم الذراعين واليدين")
    if not action:
        raise ValueError("Unknown movement · حركة غير معروفة")
    side = _side(text, previous_side)
    fingers = _detected(text, _FINGERS)
    if fingers:
        if len(fingers) != 1 or action not in {"ELBOW_FLEX", "CLOSE"}:
            raise ValueError("Specify a single supported finger movement · حدّد إصبعًا واحدًا للثني")
        action = fingers[0]
    if action in {"OPEN", "CLOSE"}:
        return f"{action}_{side}_HAND" if side != "BOTH" else f"{action}_BOTH_HANDS", side
    if side == "BOTH" and action == "ARM_REACH":
        return "BILATERAL_REACH", side
    return normalize_intent(f"{side}_{action}"), side


def parse_text_sequence(source: str) -> SignalSequence:
    if not source.strip() or len(source) > 400:
        raise ValueError("Enter up to 400 characters · اكتب أمرًا لا يتجاوز 400 حرف")
    full_text = _normalize(source)
    spoken = unicodedata.normalize("NFC", source.casefold())
    stop_vietnamese = re.search(r"(?<!\w)(?:đừng|dừng|ngừng)(?!\w)", spoken)
    if _matches(full_text, _STOP) or stop_vietnamese:
        events = (SignalEvent(0, "SAFE_STOP"),)
    else:
        if _matches(full_text, _INFO):
            raise ValueError("Enter a movement command · اكتب طلب حركة مباشرًا")
        steps = _PHRASE_SEPARATOR.split(source.strip())
        if not 1 <= len(steps) <= 6 or any(not _normalize(step) for step in steps):
            raise ValueError("Use up to six explicit steps · اكتب ست خطوات واضحة على الأكثر")
        parsed: list[SignalEvent] = []
        elapsed = 0.0
        side: str | None = None
        for step in steps:
            text = _normalize(step)
            if _matches(text, _RESET):
                intent, side = "RETURN_NEUTRAL", None
            else:
                intent, side = _action(text, side)
            duration = (
                1.15
                if _matches(text, "ببطء|بشويش|بهدوء|slowly|từ từ|chậm")
                else (0.38 if _matches(text, "بسرعة|بسرعه|quickly|fast|nhanh") else 0.72)
            )
            parsed.append(SignalEvent(round(elapsed, 5), intent, duration_s=duration))
            elapsed += duration + 0.2
        events = tuple(parsed)
    return SignalSequence(
        signal_id="text-command",
        name="Text-command sequence",
        description="Explicit text movement requests mapped to the existing 3D simulator.",
        source_type="manual_text",
        events=events,
    )
