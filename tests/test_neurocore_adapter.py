import pytest

from neurosafe.neurocore_adapter import NeuroCoreEEGAdapter


def test_eeg_adapter_requires_verified_feedback_and_preserves_safety_boundary():
    adapter = NeuroCoreEEGAdapter()
    with pytest.raises(ValueError, match="trusted"):
        adapter.learn((0.1, 0.8, 0.1), "LEFT", verified=False)
    for _ in range(60):
        adapter.learn((0.1, 0.8, 0.1), "LEFT", verified=True)
        adapter.learn((0.1, 0.1, 0.8), "RIGHT", verified=True)
    assert adapter.infer((0.1, 0.8, 0.1)).label == "LEFT"
    assert adapter.infer((0.1, 0.1, 0.8)).label == "RIGHT"
    assert not hasattr(adapter, "safety_gate")


def test_eeg_adapter_rejects_invalid_probabilities():
    adapter = NeuroCoreEEGAdapter()
    with pytest.raises(ValueError):
        adapter.infer((0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        adapter.infer((0.2, float("nan"), 0.8))


def test_p3_eeg_adapter_preserves_temporal_windows_and_verified_learning():
    adapter = NeuroCoreEEGAdapter(architecture="p3")
    left = ((0.1, 0.7, 0.2), (0.1, 0.8, 0.1), (0.2, 0.7, 0.1))
    right = tuple(reversed(left))
    with pytest.raises(ValueError, match="trusted"):
        adapter.learn(left, "LEFT", verified=False)
    for _ in range(12):
        adapter.learn(left, "LEFT", verified=True)
        adapter.learn(right, "RIGHT", verified=True)
    assert adapter.architecture == "p3"
    assert adapter.infer(left).label == "LEFT"
    assert adapter.infer(right).label == "RIGHT"
    assert not hasattr(adapter, "safety_gate")
