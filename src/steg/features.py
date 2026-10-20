"""Compact handcrafted spatial and JPEG coefficient feature extractors."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _residual_pair(data: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Return pairwise differences for a signed one-pixel displacement."""
    height, width = data.shape
    row_start, row_end = max(0, -dy), min(height, height - dy)
    col_start, col_end = max(0, -dx), min(width, width - dx)
    first = data[row_start:row_end, col_start:col_end]
    second = data[row_start + dy:row_end + dy, col_start + dx:col_end + dx]
    return second - first


def pad_feature_vector(vector: np.ndarray, width: int) -> np.ndarray:
    """Right-pad a domain-specific feature vector to the shared cache width."""
    values = np.asarray(vector, dtype=np.float64).reshape(-1)
    if values.size > width:
        raise ValueError(f"Feature vector has {values.size} values; model expects {width}")
    return np.pad(values, (0, width - values.size))


def spatial_features(image: np.ndarray, spam_T: int = 2) -> np.ndarray:
    """Extract normalized residual co-occurrences and LSB statistics."""
    data = np.asarray(image, dtype=np.int16)
    features: list[float] = []
    shifts = [(0, 1), (1, 0), (1, 1), (1, -1)]
    histograms = []
    # SPAM-lite: second-order co-occurrences of three neighboring residuals.
    for dy, dx in shifts:
        residual = np.clip(_residual_pair(data, dy, dx), -spam_T, spam_T) + spam_T
        if residual.shape[1] < 3:
            hist = np.zeros((2 * spam_T + 1) ** 3)
        else:
            triplets = np.stack((residual[:, :-2], residual[:, 1:-1], residual[:, 2:]), axis=-1).reshape(-1, 3)
            codes = triplets[:, 0] * (2 * spam_T + 1) ** 2 + triplets[:, 1] * (2 * spam_T + 1) + triplets[:, 2]
            hist = np.bincount(codes, minlength=(2 * spam_T + 1) ** 3).astype(float)
            hist /= max(1.0, hist.sum())
        histograms.append(hist)
    features.extend(np.mean(histograms[:2], axis=0))
    features.extend(np.mean(histograms[2:], axis=0))
    lsb = data & 1
    features.extend([float(lsb.mean()), float(np.mean(lsb[:, 1:] == lsb[:, :-1])),
                     float(np.mean(lsb[1:, :] == lsb[:-1, :])),
                     float(-np.mean([p * np.log2(p) for p in np.bincount(lsb.ravel(), minlength=2) / lsb.size if p > 0]))])
    return np.asarray(features, dtype=np.float64)


def dct_features(path: str | Path, hist_range: int = 5, modes: int = 9) -> np.ndarray:
    """Extract coefficient histograms and simple AC statistics from JPEG."""
    import jpeglib
    y = np.asarray(jpeglib.read_dct(str(path)).Y)
    # Normalize to [block_y, block_x, frequency_y, frequency_x].
    if y.ndim == 5:
        y = y[:, 0]
    if y.ndim != 4:
        raise ValueError(f"Unexpected jpeglib luminance layout: {y.shape}")
    coeffs = y.reshape(-1, 8, 8)
    positions = [(v, u) for v in range(8) for u in range(8) if (v, u) != (0, 0)][:modes]
    edges = np.arange(-hist_range - .5, hist_range + 1.5)
    values: list[float] = []
    ac_mask = np.ones((8, 8), dtype=bool)
    ac_mask[0, 0] = False
    ac = coeffs[:, ac_mask].ravel()
    for v, u in positions:
        hist, _ = np.histogram(coeffs[:, v, u], bins=edges)
        values.extend(hist / max(1, hist.sum()))
    hist, _ = np.histogram(ac, bins=edges)
    values.extend(hist / max(1, hist.sum()))
    values.extend([float(np.mean(ac == k)) for k in [0, 1, -1, 2, -2]])
    # Small neighboring-block co-occurrence tables for the three lowest AC modes.
    for v, u in positions[:3]:
        mode = y[:, :, v, u]
        left, right = mode[:, :-1], mode[:, 1:]
        left_state = np.sign(np.clip(left, -1, 1)).astype(int) + 1
        right_state = np.sign(np.clip(right, -1, 1)).astype(int) + 1
        table = np.bincount((left_state * 3 + right_state).ravel(), minlength=9).astype(float)
        table /= max(1.0, table.sum())
        values.extend(table)
    return np.asarray(values, dtype=np.float64)


def extract_features(image: np.ndarray, domain: str, path: str | Path | None = None) -> np.ndarray:
    """Dispatch feature extraction by image domain."""
    if domain == "spatial":
        return spatial_features(image)
    if domain == "dct" and path is not None:
        return dct_features(path)
    raise ValueError("DCT features need a JPEG path")
