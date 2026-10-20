"""Shared reproducibility, image I/O, logging, and timing helpers."""
from __future__ import annotations

import logging
import random
import time
from functools import wraps
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
from PIL import Image

F = TypeVar("F", bound=Callable[..., Any])


def set_seed(seed: int) -> None:
    """Seed Python and NumPy random generators."""
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name: str) -> logging.Logger:
    """Return a consistently configured logger."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return logging.getLogger(name)


def read_gray(path: str | Path) -> np.ndarray:
    """Read an image as an 8-bit grayscale array."""
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def save_gray(image: np.ndarray, path: str | Path) -> None:
    """Save a uint8 grayscale image as PNG."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="L").save(target)


def timed(func: F) -> F:
    """Measure each invocation and expose elapsed seconds on the wrapper."""
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - started
        wrapper.last_runtime_seconds = elapsed  # type: ignore[attr-defined]
        return result
    return wrapper  # type: ignore[return-value]
