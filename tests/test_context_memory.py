import pytest

from neurosafe.embodied.context import (
    ContextLibrary,
    PredictiveMotorController,
    predict_pose,
)
from neurosafe.embodied.controller import MotorController
from neurosafe.embodied.world import DT, Observation, Pose, Twist

CRUISE = Twist(0.44, 0.0)


def feed(library, gain_f, gain_t=1.0, ticks=6, command=CRUISE, start=0.0):
    """Noise-free closed-form observations of a body with the given true gains."""

    pose, time, events = Pose(0.0, 0.0, 0.0), start, []
    for _ in range(ticks):
        prior = Observation(time, pose, ())
        pose = pose.advance(Twist(command.forward * gain_f, command.turn * gain_t), DT)
        time = round(time + DT, 8)
        events.append(library.observe(prior, Observation(time, pose, ()), command))
    return events


def test_forward_model_scales_motion_by_gain():
    start = Pose(0.0, 0.0, 0.0)
    assert predict_pose(start, Twist(1.0, 0.0), 0.5, 1.0, 1.0).x == pytest.approx(0.5)
    assert predict_pose(start, Twist(0.0, 1.0), 1.0, 0.5, 1.0).heading == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [
    {"forgetting": 1.0}, {"switch_margin": -1.0}, {"window": 2}, {"max_contexts": 1},
    {"create_patience": 0}, {"merge_tolerance": 1.0}, {"stall_gain": float("nan")},
    {"fit_samples": 20},
])
def test_library_rejects_invalid_parameters(bad):
    with pytest.raises(ValueError):
        ContextLibrary(**bad)


def test_library_creates_then_recalls_without_a_marker():
    library = ContextLibrary()
    feed(library, 1.0)
    assert library.created == 0
    kinds = [e.kind for e in feed(library, 0.6, ticks=6, start=0.6)]
    assert "create" in kinds and library.created == 1
    assert library.current.forward == pytest.approx(0.6, abs=0.06)
    feed(library, 1.0, ticks=6, start=1.2)
    assert library.current.name == "ctx0"
    feed(library, 0.6, ticks=6, start=1.8)
    assert library.created == 1 and library.recalled >= 2  # mud was recalled, not relearned


def test_library_latches_a_stall_and_ignores_uninformative_steps():
    library = ContextLibrary()
    kinds = [e.kind for e in feed(library, 0.0, ticks=8)]
    assert "stall" in kinds
    idle = ContextLibrary()
    assert feed(idle, 1.0, command=Twist(0.0, 0.0), ticks=3)[-1].kind == "none"
    far = Observation(5.0, Pose(0, 0, 0), ())
    assert idle.observe(Observation(0.0, Pose(0, 0, 0), ()), far, Twist(0.44, 0)).kind == "none"


def test_checkpoint_roundtrip_and_validation():
    library = ContextLibrary()
    feed(library, 0.6, ticks=10)
    data = library.to_dict(min_ticks=3)
    restored = ContextLibrary.from_dict(data)
    assert {c.name for c in restored.contexts} == {c["name"] for c in data["contexts"]}
    assert restored.current.name == "ctx0"  # starts on the context nearest nominal
    low = {"contexts": [{"name": "a", "forward": 0.1, "turn": 1.0}]}
    for bad in ({"contexts": []}, low, {"contexts": [{"name": "a", "forward": 9.0, "turn": 1.0}]},
                {"contexts": [{"name": "a", "forward": 1.0, "turn": 1.0},
                              {"name": "a", "forward": 0.6, "turn": 1.0}]}):
        with pytest.raises(ValueError):
            ContextLibrary.from_dict(bad)


def test_library_stays_bounded_and_merges_near_duplicates():
    library = ContextLibrary(max_contexts=3)
    for index, gain in enumerate((0.5, 0.7, 0.85, 1.2, 0.58)):
        feed(library, gain, ticks=8, start=index * 2.0)
    assert len(library.contexts) <= 3
    with pytest.raises(ValueError):
        library.configure_sensors(0.0, 0.003)
    library.configure_sensors(0.002, 0.003)
    assert library.sigma_forward == pytest.approx(2**0.5 * 0.002 / DT)


def test_predictive_clearance_is_opt_in_and_uses_model_gain():
    plain, predictive = MotorController("fixed"), MotorController("fixed", predictive_clearance=True)
    predictive.model.forward = 1.2
    motion = Twist(0.4, 0.2)
    assert plain.physical_motion(motion) is motion
    assert predictive.physical_motion(motion).forward == pytest.approx(0.48)
    with pytest.raises(TypeError):
        MotorController("fixed", predictive_clearance=1)


def test_controller_option_validation_and_cap_effect():
    with pytest.raises(ValueError):
        PredictiveMotorController(command_cap=0.9)
    from neurosafe.embodied.shift import COMMAND_CAP_MPS, ShiftMission

    mission = ShiftMission("mud-ice", 1000, "contextual-capped")
    while not mission.finished:
        mission.step()
        assert mission.controller._last_cmd.forward <= COMMAND_CAP_MPS + 1e-9
    assert mission.reached_goal
