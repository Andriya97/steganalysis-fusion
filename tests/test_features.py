import numpy as np

from steg.features import spatial_features


def test_spatial_features_are_fixed_and_finite():
    image = np.arange(128 * 128, dtype=np.uint8).reshape(128, 128)
    first = spatial_features(image)
    second = spatial_features(image)
    assert first.shape == second.shape
    assert np.isfinite(first).all()
    assert np.array_equal(first, second)
