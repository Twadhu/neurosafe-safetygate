import numpy as np

from neurosafe.raw_eeg_p3 import _probabilities


def test_raw_window_decoders_return_ordered_normalized_probabilities():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(24, 18))
    y = np.arange(24) % 3
    fit = np.arange(24) < 18
    probabilities = _probabilities(x, fit, y)
    assert probabilities.shape == (24, 3, 3)
    np.testing.assert_allclose(probabilities.sum(axis=2), 1.0)
    assert np.all(probabilities >= 0)
