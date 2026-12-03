import pytest

from neurosafe.robotics.replay import replay_signal
from neurosafe.robotics.signals import SignalEvent, SignalSequence
from neurosafe.robotics.visualization import build_robot_figure


def _long_signal():
    return SignalSequence(
        signal_id="visual-test",
        name="Visualization test",
        description="",
        source_type="test",
        events=(
            SignalEvent(0.0, "LEFT_ARM_REACH", confidence=0.98, duration_s=0.6),
            SignalEvent(7.2, "CLOSE_RIGHT_HAND", confidence=0.96, duration_s=0.6),
        ),
    )


def test_plotly_figure_contains_bilateral_rig_animation_and_timeline():
    pytest.importorskip("plotly")
    replay = replay_signal(_long_signal(), fps=12)
    figure = build_robot_figure(replay, playback_speed=1.25)

    assert len(figure.data) == 7
    assert len(figure.frames) == len(replay.frames)
    assert list(figure.frames[0].traces) == [1, 2, 3, 4, 5, 6]
    assert figure.layout.scene.aspectmode == "manual"
    assert len(figure.layout.updatemenus[0].buttons) == 2
    assert figure.layout.sliders[0].steps[-1].label == f"{replay.duration_s:.1f}s"


def test_plotly_figure_rejects_non_positive_playback_speed():
    pytest.importorskip("plotly")
    replay = replay_signal(_long_signal(), fps=8)
    with pytest.raises(ValueError, match="Playback speed"):
        build_robot_figure(replay, playback_speed=0)
