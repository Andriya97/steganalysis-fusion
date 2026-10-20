"""Sample Pair Analysis message-length estimators."""
from __future__ import annotations

import numpy as np


def _pairs(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(img, dtype=np.int32)
    if data.ndim != 2:
        raise ValueError("SPA expects a grayscale image")
    u = np.concatenate((data[:, :-1].ravel(), data[:-1, :].ravel()))
    v = np.concatenate((data[:, 1:].ravel(), data[1:, :].ravel()))
    return u, v


def _smaller_root(a: float, b: float, c: float) -> float:
    disc = b * b - 4 * a * c
    if disc < 0 or abs(a) < 1e-12:
        return float("nan")
    roots = [(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)]
    return float(min(roots))


def spa_estimate_simple(img: np.ndarray) -> float:
    """Estimate payload using the simple SPA quadratic (Eq. 35)."""
    u, v = _pairs(img); n = u.size; ve = (v & 1) == 0
    x = int(np.sum((ve & (u < v)) | (~ve & (u > v))))
    y = int(np.sum((ve & (u > v)) | (~ve & (u < v))))
    c0 = int(np.sum((u >> 1) == (v >> 1)))
    return _smaller_root(.5 * c0, 2 * x - n, y - x)


def spa_estimate_robust(img: np.ndarray, j: int = 30) -> float:
    """Estimate payload using robust SPA Eq. 18 with 4-connected pairs."""
    u, v = _pairs(img); diff = np.abs(u - v); limit = 2 * j + 3
    d = np.bincount(diff, minlength=limit)
    odd = (diff & 1) == 1
    even_component_larger = (np.maximum(u, v) & 1) == 0
    xc = np.bincount(diff[odd & even_component_larger], minlength=limit)
    yc = np.bincount(diff[odd & ~even_component_larger], minlength=limit)
    s = sum(int(yc[2 * m + 1]) - int(xc[2 * m + 1]) for m in range(j + 1))
    cdiff = np.abs((u >> 1) - (v >> 1))
    c0 = np.sum(cdiff == 0); cj = np.sum(cdiff == j + 1)
    aa = (2 * c0 - cj) / 4
    bb = -(2 * d[0] - d[2 * j + 2] + 2 * s) / 2
    return _smaller_root(aa, bb, s)


def spa_estimate(img: np.ndarray, j: int = 30) -> float:
    """Public main estimator alias (robust SPA)."""
    return spa_estimate_robust(img, j)
