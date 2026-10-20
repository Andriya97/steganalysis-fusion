"""JSteg-style JPEG coefficient embedding through jpeglib."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _read(path: str | Path):
    try:
        import jpeglib
    except ImportError as exc:
        raise RuntimeError("DCT embedding requires jpeglib; install requirements.txt") from exc
    return jpeglib.read_dct(str(path))


def _eligible(y: np.ndarray) -> np.ndarray:
    if y.ndim != 4 or y.shape[-2:] != (8, 8):
        raise ValueError(f"Expected luminance coefficients with shape [blocks_y, blocks_x, 8, 8], got {y.shape}")
    carrier = np.ones(y.shape, dtype=bool)
    carrier[..., 0, 0] = False
    return carrier & (y != 0) & (y != 1)


def embed_dct(input_path: str | Path, output_path: str | Path, payload: float, seed: int) -> np.ndarray:
    """Embed random bits in eligible quantized luminance AC coefficients."""
    image = _read(input_path)
    y = np.asarray(image.Y).copy()
    eligible = _eligible(y)
    flat = np.flatnonzero(eligible)
    n_bits = int(round(payload * flat.size))
    rng = np.random.default_rng(seed)
    chosen = rng.permutation(flat)[:n_bits]
    bits = rng.integers(0, 2, n_bits, dtype=np.int16)
    y.flat[chosen] = (y.flat[chosen] & ~1) | bits
    image.Y = y
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.write_dct(str(target))
    return bits.astype(np.uint8)


def extract_dct(path: str | Path, payload: float, seed: int) -> np.ndarray:
    """Extract the deterministic selected coefficient LSBs from a stego JPEG."""
    image = _read(path)
    y = np.asarray(image.Y)
    eligible = _eligible(y)
    flat = np.flatnonzero(eligible)
    n_bits = int(round(payload * flat.size))
    chosen = np.random.default_rng(seed).permutation(flat)[:n_bits]
    return (y.flat[chosen] & 1).astype(np.uint8)
