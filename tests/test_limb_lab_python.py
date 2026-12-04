from pathlib import Path

import numpy as np
import pytest

from neurosafe.robotics.kinematics import ARM_DIRECTIONS, arm_forward_kinematics, neutral_pose
from neurosafe.robotics.limb_lab_eeg import (
    decide,
    decode_window,
    load_limb_lab_eeg,
    make_eeg_sequence,
    recompute_recorded_window,
    summarize,
)
from neurosafe.robotics.replay import replay_signal
from neurosafe.robotics.text_commands import parse_text_sequence

DATA = Path(__file__).resolve().parents[1] / "data/limb_lab/physionet_s008_v4.json.gz"


@pytest.mark.parametrize(
    ("command", "intent"),
    [
        ("أنزل ذراعك اليمنى", "RIGHT_ARM_LOWER"),
        ("حرّك يدك اليسرى إلى الأسفل", "LEFT_ARM_LOWER"),
        ("اهبط بالذراع اليمنى", "RIGHT_ARM_LOWER"),
        ("raise both arms", "BOTH_ARM_RAISE"),
        ("حرّك يدك اليمنى للخلف", "RIGHT_ARM_BACK"),
        ("حرّك يدك اليسرى للداخل", "LEFT_ARM_INWARD"),
        ("ارفع يدك اليمنى فوق وقدام", "RIGHT_ARM_UP_FORWARD"),
        ("حرّك يدك اليسرى للجانب", "LEFT_ARM_SIDE"),
        ("Move your left hand forward", "LEFT_ARM_REACH"),
        ("Bạn có thể đưa chân bên phải xuống không?", None),
        ("Bạn phải nâng tay trái lên", "LEFT_ARM_RAISE"),
        ("ارجع لوضع البداية", "RETURN_NEUTRAL"),
        ("لف المعصم الأيمن للخارج", "RIGHT_WRIST_ROTATE_OUT"),
        ("اثن السبابة اليسرى", "LEFT_INDEX_FLEX"),
        ("أنزل الذراع اليمنى ثم توقف", "SAFE_STOP"),
        ("please do not raise the left arm", "SAFE_STOP"),
        ("حرّك الذراع", None),
        ("ليش ترفع اليد اليسرى؟", None),
        ("ارفع ارفع", None),
        ("ارفع يمين ويسار", None),
        ("افتح الكف الأيمن ثم", None),
        ("احب الجو", None),
        ("افتح كلتا اليدين", "OPEN_BOTH_HANDS"),
        ("ضم اليدين", "CLOSE_BOTH_HANDS"),
        ("bring both arms forward", "BILATERAL_REACH"),
        ("ارفعي بيدك اليسرى وبنفس الوقت اقبضها", None),
        ("اثن السبابة والوسطى اليسرى", None),
        ("ارفع الذراع اليمنى قدام وورا", None),
        ("", None),
    ],
)
def test_text_routes_to_original_signal_intents(command, intent):
    if intent is None:
        with pytest.raises(ValueError):
            parse_text_sequence(command)
    else:
        assert parse_text_sequence(command).events[0].intent == intent


def test_sequences_and_speed_use_the_existing_3d_motion_pipeline():
    commands = parse_text_sequence("ارفع الذراع اليمنى ببطء ثم اقبض اليد ثم افتح القبضة بسرعة")
    assert [event.intent for event in commands.events] == [
        "RIGHT_ARM_RAISE",
        "CLOSE_RIGHT_HAND",
        "OPEN_RIGHT_HAND",
    ]
    assert commands.events[0].duration_s > commands.events[2].duration_s
    result = replay_signal(commands)
    assert len(result.events) == 3
    assert result.executed_count == 3
    assert result.frames[-1].pose.left == neutral_pose().left
    assert result.frames[-1].pose.right.shoulder_pitch_deg > 100
    assert max(result.frames[-1].pose.right.finger_curl) < 0.1


def test_joint_direction_moves_the_expected_axis():
    initial = arm_forward_kinematics(neutral_pose().right, "RIGHT").joints[2]
    for suffix in ARM_DIRECTIONS:
        sequence = parse_text_sequence(
            {
                "ARM_RAISE": "raise the right arm",
                "ARM_LOWER": "lower the right arm",
                "ARM_BACK": "move the right arm back",
                "ARM_SIDE": "move the right arm outward",
                "ARM_INWARD": "move the right arm inward",
                "ARM_UP_FORWARD": "move the right arm up and forward",
            }[suffix]
        )
        pose = replay_signal(sequence).frames[-1].pose.right
        wrist = arm_forward_kinematics(pose, "RIGHT").joints[2]
        assert not np.allclose(wrist, initial)
        if suffix in {"ARM_RAISE", "ARM_UP_FORWARD"}:
            assert wrist[2] > initial[2]
        if suffix == "ARM_BACK":
            assert wrist[1] < 0
        if suffix == "ARM_SIDE":
            assert wrist[0] > initial[0]
        if suffix == "ARM_INWARD":
            assert wrist[0] < initial[0]


def test_bilateral_and_joint_actions_have_bounded_endpoints():
    both = replay_signal(parse_text_sequence("raise both arms")).frames[-1].pose
    assert both.left == both.right
    elbow = (
        replay_signal(parse_text_sequence("bend the left elbow then extend the left elbow"))
        .frames[-1]
        .pose
    )
    assert elbow.left.elbow_flex_deg == pytest.approx(8.0)
    wrist = replay_signal(parse_text_sequence("turn the right wrist outward")).frames[-1].pose
    assert wrist.right.forearm_roll_deg == pytest.approx(-80.0)


def test_original_v4_scores_and_raw_windows_are_reproducible_in_python():
    model = load_limb_lab_eeg(DATA)
    totals = summarize(model, model.rest_threshold, model.margin)
    assert totals == {
        "windows": 60,
        "rest_windows": 30,
        "movement_windows": 30,
        "top_class_correct": 32,
        "movement_correct": 2,
        "wrong_movement": 6,
        "rest_false_motion": 2,
    }
    embedded = [window for window in model.windows if window.raw_uv_i16le is not None]
    assert len(embedded) == 5
    for window in embedded:
        actual = recompute_recorded_window(model, window)
        np.testing.assert_allclose(actual, window.scores, atol=0.007, rtol=0)
    with pytest.raises(ValueError, match="saved scores"):
        recompute_recorded_window(model, next(w for w in model.windows if w.raw_uv_i16le is None))
    with pytest.raises(ValueError, match="non-flat"):
        decode_window(model, np.zeros((64, 400)))


def test_eeg_abstention_and_unsupported_foot_motion_stay_still():
    model = load_limb_lab_eeg(DATA)
    low = decide(model, (0.12, 0.45, 0.13, 0.15, 0.15), 0.60, 0.05)
    assert low.reason == "below_score_threshold"
    close = decide(model, (0.05, 0.43, 0.41, 0.06, 0.05), 0.40, 0.05)
    assert close.reason == "below_score_margin"
    feet = decide(model, (0.01, 0.01, 0.01, 0.01, 0.96), 0.6, 0.05)
    assert feet.output == "BOTH_FEET"
    replay = replay_signal(make_eeg_sequence(model, model.windows[0], feet))
    assert replay.executed_count == 0
    assert "Foot imagery" in replay.events[0].note
    hand = decide(model, (0.01, 0.96, 0.01, 0.01, 0.01), 0.6, 0.05)
    replay = replay_signal(make_eeg_sequence(model, model.windows[0], hand))
    assert replay.executed_count == 1
    assert replay.frames[-1].pose.left.finger_curl[0] > 0.8
    with pytest.raises(ValueError, match="normalized"):
        decide(model, (1.0, 1.0, 1.0, 1.0, 1.0), 0.6, 0.05)
