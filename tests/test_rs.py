import numpy as np

from steg.rs import _flip, rs_estimate, rs_estimate_window


def test_flip1_is_an_involution():
    values = np.arange(256, dtype=np.int16).reshape(64, 4)
    once = _flip(values, (1, 1, 1, 1))
    twice = _flip(once, (1, 1, 1, 1))
    assert np.array_equal(twice, values)


def test_rs_api_returns_finite_or_nan_and_window_map():
    from skimage.data import camera
    image = camera().astype(np.uint8)
    value, details = rs_estimate(image, return_details=True)
    assert isinstance(value, float)
    assert "d0" in details and "valid" in details
    assert rs_estimate_window(image, 64, 32).ndim == 2
