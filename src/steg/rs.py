"""Regular/Singular (RS) analysis for grayscale LSB replacement."""
from __future__ import annotations

import numpy as np


def _f(groups: np.ndarray) -> np.ndarray:
    return np.abs(np.diff(groups, axis=1)).sum(axis=1)


def _flip(groups: np.ndarray, mask: tuple[int, ...] | list[int]) -> np.ndarray:
    out = groups.astype(np.int16, copy=True)
    for idx, kind in enumerate(mask):
        if kind == 1:
            out[:, idx] = groups[:, idx] ^ 1
        elif kind == -1:
            out[:, idx] = ((groups[:, idx] + 1) ^ 1) - 1
    return np.clip(out, 0, 255)


def rs_counts(img: np.ndarray, mask: tuple[int, ...] = (0, 1, 1, 0), n: int = 4) -> tuple[float, ...]:
    """Return regular/singular fractions for M and -M masks."""
    image = np.asarray(img, dtype=np.uint8)
    if image.ndim != 2 or n != len(mask):
        raise ValueError("Expected a grayscale image and mask length equal to group size")
    h, w = image.shape
    groups = image[:, : (w // n) * n].astype(np.int16).reshape(-1, n)
    base = _f(groups)
    fm, fn = _f(_flip(groups, mask)), _f(_flip(groups, [-m for m in mask]))
    total = len(groups)
    return ((fm > base).sum() / total, (fm < base).sum() / total,
            (fn > base).sum() / total, (fn < base).sum() / total)


def rs_estimate(img: np.ndarray, mask: tuple[int, ...] = (0, 1, 1, 0), n: int = 4,
                return_details: bool = False):
    """Estimate LSB message fraction and optionally return raw RS differences."""
    image = np.asarray(img, dtype=np.uint8)
    a, b = rs_counts(image, mask, n), rs_counts(image ^ np.uint8(1), mask, n)
    d0, d1 = a[0] - a[1], b[0] - b[1]
    dn0, dn1 = a[2] - a[3], b[2] - b[3]
    A, B, C = 2 * (d1 + d0), dn0 - dn1 - d1 - 3 * d0, d0 - dn0
    roots = np.roots([A, B, C]) if abs(A) > 1e-12 else np.array([-C / B]) if abs(B) > 1e-12 else np.array([])
    real_roots = [float(root.real) for root in roots if abs(root.imag) < 1e-8]
    x = min(real_roots, key=abs) if real_roots else np.nan
    denom = x - 0.5
    estimate = x / denom if np.isfinite(x) and abs(denom) > 1e-12 else np.nan
    details = {"d0": d0, "d1": d1, "dn0": dn0, "dn1": dn1,
               "counts_a": a, "counts_b": b, "valid": bool(np.isfinite(estimate))}
    return (estimate, details) if return_details else estimate


def rs_estimate_window(img: np.ndarray, window: int = 64, stride: int = 32) -> np.ndarray:
    """Return a grid of RS estimates on overlapping image windows."""
    image = np.asarray(img, dtype=np.uint8)
    if window < 4 or stride <= 0:
        raise ValueError("window must be >=4 and stride positive")
    ys = list(range(0, max(1, image.shape[0] - window + 1), stride))
    xs = list(range(0, max(1, image.shape[1] - window + 1), stride))
    if not ys or ys[-1] != image.shape[0] - window:
        ys.append(max(0, image.shape[0] - window))
    if not xs or xs[-1] != image.shape[1] - window:
        xs.append(max(0, image.shape[1] - window))
    return np.array([[rs_estimate(image[y:y + window, x:x + window]) for x in xs] for y in ys])
