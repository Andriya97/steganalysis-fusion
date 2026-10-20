"""Evaluate transformation robustness with fixed trained detectors."""
from __future__ import annotations

import argparse
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score
from skimage.transform import resize

from steg.config import load_config
from steg.features import dct_features, pad_feature_vector, spatial_features
from steg.rs import rs_estimate
from steg.spa import spa_estimate
from steg.utils import read_gray

_MODELS: dict[str, object] = {}


def _load_models(spatial_path: str, dct_path: str) -> None:
    global _MODELS
    _MODELS = {"spatial": joblib.load(spatial_path), "dct": joblib.load(dct_path)}


def _jpeg_bytes(image: np.ndarray, quality: int) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image, dtype=np.uint8)).save(buffer, format="JPEG", quality=quality, subsampling=0)
    return buffer.getvalue()


def _transform(image: np.ndarray, kind: str, value: float, quality: int) -> np.ndarray:
    if kind == "jpeg":
        return np.asarray(Image.open(io.BytesIO(_jpeg_bytes(image, int(value)))).convert("L"), dtype=np.uint8)
    if kind == "resize":
        resized = resize(image, (max(1, int(image.shape[0] * value)), max(1, int(image.shape[1] * value))), preserve_range=True)
        return np.asarray(Image.fromarray(np.asarray(resized, dtype=np.uint8)).resize((image.shape[1], image.shape[0]), Image.Resampling.LANCZOS), dtype=np.uint8)
    if kind == "noise":
        return np.clip(image.astype(float) + np.random.default_rng(42).normal(0, value, image.shape), 0, 255).astype(np.uint8)
    if kind == "blur":
        return np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(value)), dtype=np.uint8)
    raise ValueError(f"Unknown transform: {kind}")


def _score_one(row: dict, root: str, cache_path: str, name: str, kind: str,
               value: float, quality: int, model_path: str) -> dict:
    root_path = Path(root)
    image = _transform(read_gray(root_path / row["file_path"]), kind, value, quality)
    domain = row["domain"]
    jpeg_path = Path(cache_path) / f"{row['cover_id']}_{domain}_{int(row['payload']*100)}_{name}.jpg"
    jpeg_path.write_bytes(_jpeg_bytes(image, quality))
    feature = spatial_features(image) if domain == "spatial" else dct_features(jpeg_path)
    if domain not in _MODELS:
        _MODELS[domain] = joblib.load(model_path)
    model = _MODELS[domain]
    feature = pad_feature_vector(feature, model.n_features_in_)
    svm_score = float(model.decision_function(feature.reshape(1, -1))[0])
    return {"cover_id": row["cover_id"], "payload": row["payload"], "label": row["label"],
            "svm": svm_score, "rs": rs_estimate(image), "spa": spa_estimate(image)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=4)
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = cfg["project_root"]
    labels = pd.read_csv(root / "data/labels.csv")
    labels = labels[(labels.split == "test") & (labels.source == "own")]
    if args.smoke:
        labels = labels[labels.cover_id.isin(labels.cover_id.drop_duplicates().head(cfg["data"]["smoke_n_covers"]))]
    cache = root / "results/robustness_cache"
    cache.mkdir(parents=True, exist_ok=True)
    models = cfg["paths"]["models"]
    transforms = ([ (f"jpeg_q{q}", "jpeg", float(q), q) for q in cfg["robustness"]["jpeg_qualities"] ]
                  + [ (f"resize_{f}", "resize", float(f), cfg["data"]["jpeg_quality"]) for f in cfg["robustness"]["resize_factors"] ]
                  + [ (f"noise_{s}", "noise", float(s), cfg["data"]["jpeg_quality"]) for s in cfg["robustness"]["noise_sigmas"] ]
                  + [ (f"blur_{s}", "blur", float(s), cfg["data"]["jpeg_quality"]) for s in cfg["robustness"]["blur_sigmas"] ])
    rows = []
    output = root / "results/T6_robustness.csv"
    spatial_model = str(root / models / "svm_spatial.joblib")
    dct_model = str(root / models / "svm_dct.joblib")
    model_paths = {"spatial": spatial_model, "dct": dct_model}
    with Parallel(n_jobs=args.n_jobs, prefer="processes") as pool:
        for name, kind, value, quality in transforms:
            for domain, frame in labels.groupby("domain"):
                task_rows = frame.to_dict("records")
                scored = pool(delayed(_score_one)(row, str(root), str(cache), name, kind, value, quality,
                                                  model_paths[domain])
                              for row in task_rows)
                scored_frame = pd.DataFrame(scored)
                clean = scored_frame[scored_frame.label == 0]
                for payload in cfg["data"]["payloads"]:
                    stego = scored_frame[(scored_frame.label == 1) & np.isclose(scored_frame.payload, payload)]
                    matched = pd.concat([clean, stego], ignore_index=True)
                    for detector in ["svm", "rs", "spa"]:
                        rows.append({"transform": name, "domain": domain, "payload": payload, "detector": detector,
                                     "roc_auc": float(roc_auc_score(matched.label, matched[detector]))
                                     if matched.label.nunique() == 2 else float("nan")})
                pd.DataFrame(rows).to_csv(output, index=False)
                print(f"Robustness progress: {name} {domain}; rows={len(rows)}", flush=True)
    print(f"Phase 10 robustness complete: {len(rows)} rows")


if __name__ == "__main__":
    main()
