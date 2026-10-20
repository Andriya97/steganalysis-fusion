"""Extract and cache domain-specific features for labeled images."""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from steg.config import load_config
from steg.features import dct_features, spatial_features
from steg.utils import read_gray


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="config.yaml"); parser.add_argument("--n-jobs",type=int,default=-1); parser.add_argument("--smoke",action="store_true"); a=parser.parse_args()
    cfg=load_config(a.config); root=cfg["project_root"]; labels=pd.read_csv(root/"data/labels.csv")
    if a.smoke: labels=labels[labels.cover_id.isin(labels.cover_id.drop_duplicates().head(cfg["data"]["smoke_n_covers"]))]
    def one(row):
        started=time.perf_counter()
        path=root/row.file_path
        vector=spatial_features(read_gray(path),cfg["features"]["spam_T"]) if row.domain=="spatial" else dct_features(path,cfg["features"]["dct_hist_range"],cfg["features"]["dct_modes"])
        return vector,time.perf_counter()-started
    all_rows=list(labels.itertuples(index=False)); matrices=[]; runtimes=[]
    batch_size=512
    with Parallel(n_jobs=a.n_jobs,prefer="processes") as pool:
        for start in range(0,len(all_rows),batch_size):
            batch=all_rows[start:start+batch_size]
            extracted=pool(delayed(one)(row) for row in batch)
            batch_vectors,batch_runtimes=zip(*extracted)
            matrices.extend(batch_vectors); runtimes.extend(batch_runtimes)
            print(f"Feature extraction progress: {min(start+len(batch),len(all_rows))}/{len(all_rows)}",flush=True)
    widths={int(vector.size) for vector in matrices}
    if not widths or any(vector.ndim != 1 for vector in matrices):
        raise ValueError("Feature extractors must return non-empty 1-D vectors")
    width=max(widths)
    # Domain-specific SVMs consume separate rows, so zero padding only makes
    # the shared on-disk matrix rectangular; it adds no signal to either model.
    X=np.zeros((len(matrices),width),dtype=np.float64)
    for index,vector in enumerate(matrices): X[index,:vector.size]=vector
    np.savez_compressed(root/"data/features.npz",X=X,feature_width=np.asarray(sorted(widths),dtype=np.int32))
    labels["feature_runtime"]=runtimes
    labels.to_csv(root/"data/features_manifest.csv",index=False)
    print(f"Phase 6 feature extraction complete: {X.shape}")


if __name__=="__main__": main()
