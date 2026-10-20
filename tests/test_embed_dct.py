from pathlib import Path

import numpy as np
from PIL import Image

from steg.embed_dct import embed_dct, extract_dct
from steg.features import dct_features


def test_dct_embedding_round_trip(tmp_path: Path):
    import jpeglib
    image = np.random.default_rng(3).integers(0, 256, (64, 64), dtype=np.uint8)
    source, target = tmp_path / "cover.jpg", tmp_path / "stego.jpg"
    Image.fromarray(image).save(source, quality=75)
    expected = embed_dct(source, target, 0.2, 19)
    actual = extract_dct(target, 0.2, 19)
    assert np.array_equal(actual, expected)
    assert np.asarray(jpeglib.read_dct(str(target)).Y).shape[-2:] == (8, 8)
    features = dct_features(target)
    assert features.shape[0] == 142
    assert np.isfinite(features).all()
