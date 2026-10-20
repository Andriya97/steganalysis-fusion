"""Compute RS and SPA scores with context features for every labeled image."""
from __future__ import annotations

import argparse
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from PIL import Image

from steg.config import load_config
from steg.data_prep import descriptors
from steg.rs import rs_estimate
from steg.spa import spa_estimate, spa_estimate_simple
from steg.utils import read_gray


def _one(row: dict, root: Path, cfg: dict) -> dict:
    path = root / row["file_path"]
    image = read_gray(path)
    start = time.perf_counter(); rs, details = rs_estimate(image, tuple(cfg["rs"]["mask"]), cfg["rs"]["group_size"], True); rt = time.perf_counter()-start
    start = time.perf_counter(); spa = spa_estimate(image); simple = spa_estimate_simple(image); st = time.perf_counter()-start
    return {"file_path": row["file_path"], "rs_est": rs, "spa_est": spa,
            "spa_est_simple": simple, **{k: details[k] for k in ["d0", "d1", "dn0", "dn1"]},
            **descriptors(image), "runtime_rs": rt, "runtime_spa": st}


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="config.yaml"); parser.add_argument("--n-jobs",type=int,default=-1); parser.add_argument("--smoke",action="store_true"); a=parser.parse_args()
    cfg=load_config(a.config); root=cfg["project_root"]; labels=pd.read_csv(root/"data/labels.csv")
    if a.smoke: labels=labels[labels.cover_id.isin(labels.cover_id.drop_duplicates().head(cfg["data"]["smoke_n_covers"]))]
    rows=Parallel(n_jobs=a.n_jobs,prefer="threads")(delayed(_one)(r,root,cfg) for r in labels.to_dict("records"))
    out=pd.DataFrame(rows); out.to_csv(root/"results/stat_detectors.csv",index=False)
    nan_rates={"n_images":len(out),"rs_nan_rate":float(out.rs_est.isna().mean()),"spa_nan_rate":float(out.spa_est.isna().mean())}
    (root/"results/detector_nan_rates.json").write_text(json.dumps(nan_rates,indent=2),encoding="utf-8")
    print(f"Phase 3-5 detector extraction complete: {len(out)} images; NaN RS={nan_rates['rs_nan_rate']:.3%}, SPA={nan_rates['spa_nan_rate']:.3%}")


if __name__=="__main__": main()
