import numpy as np

from steg.embed_lsb import embed_lsb, extract_lsb


def test_lsb_embedding_is_deterministic_and_only_changes_lsb():
    image = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    a = embed_lsb(image, 0.2, 7)
    b = embed_lsb(image, 0.2, 7)
    assert np.array_equal(a, b)
    assert np.array_equal(a & 0xFE, image & 0xFE)
    rng = np.random.default_rng(7)
    expected = rng.integers(0, 2, int(round(0.2 * image.size)), dtype=np.uint8)
    assert np.array_equal(extract_lsb(a, 0.2, 7), expected)


def test_sequential_payload_touches_prefix_only():
    image = np.full((10, 10), 128, dtype=np.uint8)
    result = embed_lsb(image, 0.2, 3, "sequential")
    assert np.array_equal(result.ravel()[20:], image.ravel()[20:])


def test_random_lsb_mismatch_fraction_is_near_half_payload():
    image = np.full((256, 256), 120, dtype=np.uint8)
    result = embed_lsb(image, 0.2, 11)
    changed = np.mean(image != result)
    assert abs(changed - 0.1) < 0.02
