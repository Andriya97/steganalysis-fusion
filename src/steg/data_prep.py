"""Cover preparation, descriptors, and cover-level split creation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from skimage.measure import shannon_entropy

from .utils import read_gray

EXTENSIONS = {".png", ".bmp", ".pgm", ".tif", ".tiff", ".jpg", ".jpeg"}


def descriptors(image: np.ndarray) -> dict[str, float]:
    """Compute simple image content and noise descriptors."""
    from scipy.ndimage import laplace, sobel
    data = image.astype(np.float32)
    gx, gy = sobel(data, axis=1), sobel(data, axis=0)
    return {"mean_grad": float(np.mean(np.hypot(gx, gy))),
            "lap_var": float(np.var(laplace(data))), "entropy": float(shannon_entropy(image))}


def prepare_covers(raw_dir: str | Path, out_dir: str | Path, splits_path: str | Path,
                   image_size: int = 512, seed: int = 42, n_covers: int | None = None,
                   split: dict[str, float] | None = None) -> pd.DataFrame:
    """Standardize images, assign seeded cover-level splits, and write splits.csv."""
    raw, out = Path(raw_dir), Path(out_dir)
    files = sorted(p for p in raw.rglob("*") if p.suffix.lower() in EXTENSIONS)
    if n_covers is not None:
        files = files[:n_covers]
    if not files:
        raise FileNotFoundError(f"No supported image files found in {raw}")
    split = split or {"train": .6, "val": .2, "test": .2}
    if not np.isclose(sum(split.values()), 1):
        raise ValueError("Split proportions must sum to 1")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    labels = np.empty(len(files), dtype=object)
    counts = {k: int(round(v * len(files))) for k, v in split.items()}
    counts[list(split)[-1]] += len(files) - sum(counts.values())
    cursor = 0
    for name, count in counts.items():
        labels[order[cursor:cursor + count]] = name
        cursor += count
    rows = []
    for index, source in enumerate(files, 1):
        with Image.open(source) as opened:
            image = ImageOps.grayscale(opened)
            w, h = image.size
            side = min(w, h)
            left, top = (w - side) // 2, (h - side) // 2
            image = image.crop((left, top, left + side, top + side)).resize((image_size, image_size), Image.Resampling.LANCZOS)
            arr = np.asarray(image, dtype=np.uint8)
        cover_id = f"cover_{index:05d}"
        target = out / f"{cover_id}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(target)
        rows.append({"cover_id": cover_id, "file_path": str(target), "split": labels[index - 1], **descriptors(arr)})
    frame = pd.DataFrame(rows)
    median = frame.mean_grad.median()
    frame["content_label"] = np.where(frame.mean_grad <= median, "smooth", "textured")
    target_splits = Path(splits_path)
    target_splits.parent.mkdir(parents=True, exist_ok=True)
    frame[["cover_id", "split", "content_label"]].to_csv(target_splits, index=False)
    return frame
