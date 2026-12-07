import pytest

from neurosafe.embodied.plasticity import RewardModulatedPlasticity


SKILLS = ("advance", "arc_left", "arc_right", "pivot_left", "pivot_right", "wait")


def test_positive_reward_strengthens_only_recently_fired_skill():
    learner = RewardModulatedPlasticity(SKILLS)
    learner.record(("advance",), 1.0)

    state = learner.apply_reward(0.8, 1.1)

    assert learner.weights["advance"] > 1.0
    assert learner.weights["arc_left"] == 1.0
    assert learner.weights["wait"] == 1.0
    assert state["positive_update_count"] == 1
    assert state["last_updated_skills"] == ["advance"]


def test_negative_reward_weakens_recently_fired_skill():
    learner = RewardModulatedPlasticity(SKILLS)
    learner.record(("pivot_left",), 2.0)
    learner.apply_reward(-1.0, 2.1)

    assert learner.weights["pivot_left"] < 1.0
    assert learner.weights["advance"] == 1.0
    assert learner.negative_update_count == 1


def test_weights_remain_inside_bounded_plasticity_range():
    learner = RewardModulatedPlasticity(SKILLS)
    for index in range(200):
        now = index * 0.1
        learner.record(("advance",), now)
        learner.apply_reward(1.0, now + 0.01)

    assert learner.weights["advance"] == pytest.approx(1.25)
    assert all(0.75 <= value <= 1.25 for value in learner.weights.values())


def test_safety_interlock_discards_pending_eligibility_without_erasing_learning():
    learner = RewardModulatedPlasticity(SKILLS)
    learner.record(("advance",), 1.0)
    learner.apply_reward(0.5, 1.1)
    learned = dict(learner.weights)
    learner.record(("arc_left",), 1.2)
    learner.clear_eligibility()
    learner.apply_reward(1.0, 1.3)

    assert learner.weights == learned
    assert not any(learner.eligibility.values())


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), -1.1, 1.1, True])
def test_invalid_reward_is_rejected(reward):
    learner = RewardModulatedPlasticity(SKILLS)
    with pytest.raises((TypeError, ValueError), match="reward"):
        learner.apply_reward(reward, 1.0)


def test_invalid_clock_and_unknown_skill_are_rejected():
    learner = RewardModulatedPlasticity(SKILLS)
    with pytest.raises(ValueError, match="unknown motor skill"):
        learner.record(("teleport",), 1.0)
    learner.record(("advance",), 1.0)
    with pytest.raises(ValueError, match="backwards"):
        learner.apply_reward(0.5, 0.5)
