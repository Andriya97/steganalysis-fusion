"""Random and sequential LSB replacement with deterministic extraction."""
from __future__ import annotations

import numpy as np


def _selection(size: int, payload: float, seed: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    if not 0 <= payload <= 1:
        raise ValueError("payload must be between 0 and 1")
    rng = np.random.default_rng(seed)
    count = int(round(payload * size))
    bits = rng.integers(0, 2, count, dtype=np.uint8)
    indices = rng.permutation(size)[:count] if mode == "random" else np.arange(count)
    if mode not in {"random", "sequential"}:
        raise ValueError(f"Unsupported LSB mode: {mode}")
    return indices, bits


def embed_lsb(img: np.ndarray, payload: float, seed: int, mode: str = "random") -> np.ndarray:
    """Replace the selected pixels' LSBs with deterministic pseudorandom bits."""
    flat = np.asarray(img, dtype=np.uint8).ravel().copy()
    indices, bits = _selection(flat.size, payload, seed, mode)
    flat[indices] = (flat[indices] & np.uint8(0xFE)) | bits
    return flat.reshape(np.asarray(img).shape)


def extract_lsb(stego: np.ndarray, payload: float, seed: int, mode: str = "random") -> np.ndarray:
    """Extract the LSB payload at the deterministic embedding positions."""
    indices, _ = _selection(np.asarray(stego).size, payload, seed, mode)
    return (np.asarray(stego, dtype=np.uint8).ravel()[indices] & 1).astype(np.uint8)
