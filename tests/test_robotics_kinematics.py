import numpy as np
import pytest

from neurosafe.robotics.kinematics import (
    ArmPose,
    arm_forward_kinematics,
    neutral_pose,
    pose_for_intent,
)


def test_forward_kinematics_builds_two_articulated_arms_and_five_digits():
    pose = neutral_pose()
    left = arm_forward_kinematics(pose.left, "LEFT")
    right = arm_forward_kinematics(pose.right, "RIGHT")

    assert [name for name, _ in left.bones] == [
        "upper_arm",
        "forearm",
        "palm",
        "finger_index",
        "finger_middle",
        "finger_ring",
        "finger_pinky",
        "thumb",
    ]
    assert left.joints.shape == (9, 3)
    assert right.joints.shape == (9, 3)
    assert np.all(np.isfinite(left.joints))
    assert left.joints[0, 0] < 0 < right.joints[0, 0]


def test_hand_open_close_and_pinch_change_only_the_requested_hand():
    initial = neutral_pose()
    closed = pose_for_intent(initial, "CLOSE_LEFT_HAND")
    assert all(value > 0.9 for value in closed.left.finger_curl)
    assert closed.right == initial.right

    opened = pose_for_intent(closed, "OPEN_LEFT_HAND")
    assert all(value < 0.1 for value in opened.left.finger_curl)

    pinch = pose_for_intent(opened, "LEFT_PINCH")
    assert pinch.left.finger_curl[1] > 0.9
    assert pinch.left.thumb_opposition == pytest.approx(1.0)


def test_reach_elbow_wrist_and_individual_finger_commands_are_available():
    initial = neutral_pose()
    reach = pose_for_intent(initial, "BILATERAL_REACH")
    assert reach.left.shoulder_pitch_deg == pytest.approx(48.0)
    assert reach.right.shoulder_pitch_deg == pytest.approx(48.0)

    elbow = pose_for_intent(initial, "RIGHT_ELBOW_FLEX")
    wrist = pose_for_intent(initial, "LEFT_WRIST_ROTATE")
    index = pose_for_intent(initial, "LEFT_INDEX_FLEX")
    assert elbow.right.elbow_flex_deg == pytest.approx(112.0)
    assert wrist.left.forearm_roll_deg == pytest.approx(95.0)
    assert index.left.finger_curl[1] > 0.9
    assert index.left.finger_curl[2:] == initial.left.finger_curl[2:]


def test_pose_limits_reject_unbounded_joint_or_finger_values():
    with pytest.raises(ValueError, match="angles"):
        ArmPose(shoulder_pitch_deg=200)
    with pytest.raises(ValueError, match="five finger"):
        ArmPose(finger_curl=(0.1, 0.2))
    with pytest.raises(ValueError, match="between 0 and 1"):
        ArmPose(thumb_opposition=1.2)
