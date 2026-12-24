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
