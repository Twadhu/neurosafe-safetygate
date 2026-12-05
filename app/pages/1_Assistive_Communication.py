"""Assistive communication page for the original NeuroSafe Streamlit dashboard."""

from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from neurosafe.assistive_communication import (
    BOARD_MESSAGES,
    Board,
    CommunicationState,
    evaluate_communication,
    load_offline_windows,
    research_suggestion,
)
from neurosafe.models import RobotContext
from neurosafe.safety_gate import SafetyGate, SafetyGateConfig

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports" / "eeg-command-steering-pilot" / "trials.csv"
STATE_KEY = "neurosafe_communication_state"

# Language order: English, Arabic, Vietnamese.
COPY = {
    "title": (
        "NeuroSafe Assistive Communication",
        "NeuroSafe للتواصل المساعد",
        "Giao tiếp hỗ trợ NeuroSafe",
    ),
    "intro": (
        "Choose a phrase, confirm it, and show it to someone nearby.",
        "اختر عبارة، ثم أكّدها واعرضها على الشخص الموجود بجانبك.",
        "Chọn một câu, xác nhận và hiển thị cho người ở cạnh bạn.",
    ),
    "board": ("Communication board", "لوحة التواصل", "Bảng giao tiếp"),
    "research": ("Offline EEG research", "بحث EEG المسجّل", "Nghiên cứu EEG ngoại tuyến"),
    "category": ("Message group", "مجموعة العبارات", "Nhóm câu"),
    "answer": ("Yes or no", "نعم أو لا", "Có hoặc không"),
    "comfort": ("Comfort", "الراحة", "Thoải mái"),
    "support": ("People and breaks", "المرافقة والاستراحة", "Người hỗ trợ và nghỉ ngơi"),
    "care": ("Care needs", "احتياجات الرعاية", "Nhu cầu chăm sóc"),
    "yes": ("Yes", "نعم", "Có"),
    "no": ("No", "لا", "Không"),
    "water": ("I would like water.", "أريد ماءً.", "Tôi muốn uống nước."),
    "reposition": (
        "Please help me change position.",
        "أحتاج مساعدة في تغيير وضعيتي.",
        "Vui lòng giúp tôi đổi tư thế.",
    ),
    "contact": (
        "Please call my caregiver.",
        "أرجو أن تنادي مقدم الرعاية.",
        "Vui lòng gọi người chăm sóc của tôi.",
    ),
    "rest": ("I need to rest.", "أحتاج أن أرتاح.", "Tôi cần nghỉ ngơi."),
    "pain": ("I am in pain.", "أشعر بألم.", "Tôi đang bị đau."),
    "toilet": ("I need the toilet.", "أحتاج إلى الحمام.", "Tôi cần đi vệ sinh."),
    "preview": ("Preview", "العبارة قبل التأكيد", "Xem trước"),
    "published": (
        "Confirmed message to show on this screen",
        "العبارة المؤكدة لعرضها على هذه الشاشة",
        "Câu đã xác nhận để hiển thị trên màn hình",
    ),
    "empty": (
        "Choose a phrase to preview it.",
        "اختر عبارة لعرضها قبل التأكيد.",
        "Chọn một câu để xem trước.",
    ),
    "confirm": ("Confirm message", "أكّد العبارة", "Xác nhận câu"),
    "clear": (
        "Clear selection and display",
        "امسح الاختيار والعبارة المعروضة",
        "Xóa lựa chọn và nội dung hiển thị",
    ),
    "board_note": (
        (
            "Manual communication prototype. Messages appear on this screen only. "
            "Use the local call system for urgent help."
        ),
        (
            "نموذج أولي للتواصل اليدوي. تظهر العبارات على هذه الشاشة فقط. "
            "للمساعدة العاجلة استخدم وسيلة النداء المتاحة لديك."
        ),
        (
            "Bản thử nghiệm giao tiếp thủ công. Câu chỉ hiển thị trên màn hình này. "
            "Khi cần hỗ trợ khẩn cấp, hãy dùng hệ thống gọi tại chỗ."
        ),
    ),
    "research_note": (
        (
            "Replay of motor-imagery classifier outputs from PhysioNet. "
            "The two hand cues are mapped to candidate choices for this experiment. "
            "Suggestions here stay separate from the communication board."
        ),
        (
            "إعادة تشغيل لمخرجات تصنيف تخيّل الحركة من PhysioNet. "
            "ربطنا إشارتَي اليد باختيارين تجريبيين. تبقى اقتراحات هذا القسم منفصلة عن لوحة التواصل."
        ),
        (
            "Phát lại kết quả phân loại tưởng tượng vận động từ PhysioNet. "
            "Hai tín hiệu tay được ánh xạ thành hai lựa chọn thử nghiệm. "
            "Các đề xuất ở đây tách khỏi bảng giao tiếp."
        ),
    ),
    "missing": (
        "The recorded pilot file is unavailable.",
        "ملف دراسة EEG المسجّلة غير متاح.",
        "Tệp thử nghiệm đã ghi không khả dụng.",
    ),
    "threshold": (
        "Minimum score to suggest a message",
        "أدنى درجة لاقتراح عبارة",
        "Điểm tối thiểu để đề xuất câu",
    ),
    "coverage": (
        "{participants} participants, {rest} rest windows and {move} movement windows",
        "{participants} مشاركين، {rest} نافذة راحة و{move} نافذة تخيّل حركة",
        "{participants} người, {rest} cửa sổ nghỉ và {move} cửa sổ vận động",
    ),
    "measure": ("Measure", "المقياس", "Chỉ số"),
    "direct": ("Direct suggestion", "اقتراح مباشر", "Đề xuất trực tiếp"),
    "gate": ("SafetyGate suggestion", "اقتراح بعد بوابة الأمان", "Đề xuất qua SafetyGate"),
    "false_at_rest": ("Suggestions at rest", "اقتراح أثناء الراحة", "Đề xuất khi nghỉ"),
    "correct_during_motion": (
        "Correct choice on movement cues",
        "اختيار صحيح أثناء تخيّل الحركة",
        "Lựa chọn đúng theo tín hiệu vận động",
    ),
    "wrong_during_motion": (
        "Wrong choice on movement cues",
        "اختيار خاطئ أثناء تخيّل الحركة",
        "Lựa chọn sai theo tín hiệu vận động",
    ),
    "held_during_motion": (
        "Held on movement cues",
        "امتناع أثناء تخيّل الحركة",
        "Giữ lại theo tín hiệu vận động",
    ),
    "limits": (
        (
            "The report stores only the top class and its score. Remaining probability is "
            "distributed uniformly for the entropy check. These are software replay results; "
            "patient use and live EEG performance remain untested."
        ),
        (
            "يحتفظ التقرير بأعلى تصنيف ودرجته فقط. وُزّع الاحتمال المتبقي بالتساوي لفحص تشتت التوقع. "
            "هذه نتائج إعادة تشغيل برمجية. أداء الخوذة مع المرضى يحتاج إلى تقييم مستقل."
        ),
        (
            "Báo cáo chỉ lưu lớp cao nhất và điểm. Xác suất còn lại được chia đều để tính entropy. "
            "Đây là kết quả phát lại phần mềm. Hiệu quả EEG trực tiếp trên bệnh nhân vẫn chưa được kiểm thử."
        ),
    ),
    "sample": ("Inspect a recorded window", "افحص نافذة مسجّلة", "Kiểm tra một cửa sổ đã ghi"),
    "left": ("Left-fist imagery", "تخيّل القبضة اليسرى", "Tưởng tượng nắm tay trái"),
    "right": ("Right-fist imagery", "تخيّل القبضة اليمنى", "Tưởng tượng nắm tay phải"),
    "stop": ("Rest", "راحة", "Nghỉ"),
    "score": ("Model score", "درجة النموذج", "Điểm mô hình"),
    "expected": ("Experimental cue", "إشارة التجربة", "Tín hiệu thử nghiệm"),
    "model": ("Model prediction", "توقّع النموذج", "Dự đoán mô hình"),
    "suggestion": ("Research suggestion", "الاقتراح البحثي", "Đề xuất nghiên cứu"),
    "held": ("Hold", "امتناع", "Giữ lại"),
}

st.set_page_config(page_title="NeuroSafe Assistive Communication", layout="wide")
language = st.selectbox("Language / اللغة / Ngôn ngữ", ["English", "العربية", "Tiếng Việt"])
locale = ["English", "العربية", "Tiếng Việt"].index(language)


def tr(key: str, **values: int) -> str:
    return COPY[key][locale].format(**values)


if locale == 1:
    st.markdown(
        "<style>.stMainBlockContainer .stMarkdown {direction:rtl;text-align:right}</style>",
        unsafe_allow_html=True,
    )
st.markdown(
    """<style>[data-testid="stHorizontalBlock"] button {min-height:3.25rem}</style>""",
    unsafe_allow_html=True,
)
st.title(tr("title"))
st.caption(tr("intro"))
manual, research = st.tabs([tr("board"), tr("research")])

with manual:
    st.caption(tr("board_note"))
    state = st.session_state.setdefault(STATE_KEY, CommunicationState())
    board = st.radio(
        tr("category"),
        list(Board),
        index=list(Board).index(state.board),
        horizontal=True,
        format_func=lambda item: tr(item.value),
        key="communication_category",
    )
    state = state.change_board(board)
    for col, message in zip(st.columns(2), BOARD_MESSAGES[board], strict=True):
        if col.button(tr(message.value), key=f"message_{message.value}", use_container_width=True):
            state = state.select(message)
    confirm, clear = st.columns(2)
    if confirm.button(
        tr("confirm"),
        key="communication_confirm",
        type="primary",
        disabled=state.pending is None,
        use_container_width=True,
    ):
        state = state.confirm()
    if clear.button(tr("clear"), key="communication_clear", use_container_width=True):
        state = state.clear()
    st.session_state[STATE_KEY] = state
    if state.confirmed is not None:
        st.caption(tr("published"))
        st.success(tr(state.confirmed.value))
    elif state.pending is not None:
        st.caption(tr("preview"))
        st.subheader(tr(state.pending.value))
    else:
        st.caption(tr("empty"))


@st.cache_data(show_spinner=False)
def recorded_windows(path: Path, modification_time_ns: int):
    return load_offline_windows(path)


with research:
    st.info(tr("research_note"))
    if not REPORT.is_file():
        st.warning(tr("missing"))
    else:
        windows = recorded_windows(REPORT, REPORT.stat().st_mtime_ns)
        threshold = st.slider(tr("threshold"), 0.60, 0.99, 0.80, 0.01)
        gate = SafetyGate(SafetyGateConfig(execute_threshold=threshold))
        stats = evaluate_communication(windows, gate)
        st.caption(
            tr(
                "coverage",
                participants=stats.participants,
                rest=stats.rest_windows,
                move=stats.motion_windows,
            )
        )
        rows = []
        for metric in asdict(stats.direct):
            denominator = stats.rest_windows if metric == "false_at_rest" else stats.motion_windows
            rows.append(
                {
                    tr("measure"): tr(metric),
                    tr("direct"): f"{getattr(stats.direct, metric)} / {denominator}",
                    tr("gate"): f"{getattr(stats.gated, metric)} / {denominator}",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption(tr("limits"))
        sample = st.selectbox(
            tr("sample"),
            windows,
            key="communication_replay_window",
            format_func=lambda item: f"S{item.participant:03d}/R{item.run:02d}/{item.start_sample}",
        )
        result = research_suggestion(Board.ANSWER, sample.prediction, RobotContext(now=0), gate)
        info = st.columns(4)
        info[0].metric(tr("expected"), tr(sample.expected.value.lower()))
        info[1].metric(tr("model"), tr(sample.prediction.command.value.lower()))
        info[2].metric(tr("score"), f"{sample.prediction.confidence:.1%}")
        info[3].metric(
            tr("suggestion"), tr(result.candidate.value) if result.candidate else tr("held")
        )
