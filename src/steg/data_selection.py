"""Leakage-safe class balancing utilities for pooled-payload experiments."""
from __future__ import annotations

import numpy as np
import pandas as pd


def balanced_cover_indices(frame: pd.DataFrame, seed: int = 42) -> np.ndarray:
    """Select one clean and one randomly selected stego row per cover ID."""
    rng = np.random.default_rng(seed); chosen: list[int] = []
    for _, group in frame.groupby("cover_id", sort=True):
        clean = group[group.label == 0]
        stego = group[group.label == 1]
        if clean.empty or stego.empty:
            continue
        chosen.extend([int(clean.index[0]), int(rng.choice(stego.index.to_numpy()))])
    return np.asarray(chosen, dtype=int)
