import numpy as np

from steg.spa import spa_estimate, spa_estimate_simple


def test_spa_estimators_return_scalars_on_natural_image():
    from skimage.data import camera
    image = camera().astype(np.uint8)
    assert np.isscalar(spa_estimate(image))
    assert np.isscalar(spa_estimate_simple(image))
