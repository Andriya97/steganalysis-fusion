"""Train one grouped-CV SVM per embedding domain."""
from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from steg.config import load_config
from steg.data_selection import balanced_cover_indices
from steg.svm_model import fit_svm


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="config.yaml"); parser.add_argument("--n-jobs",type=int,default=1); parser.add_argument("--smoke",action="store_true"); a=parser.parse_args()
    cfg=load_config(a.config); root=cfg["project_root"]; manifest=pd.read_csv(root/"data/features_manifest.csv"); X=np.load(root/"data/features.npz")["X"]
    models=root/cfg["paths"]["models"]; models.mkdir(parents=True,exist_ok=True); info={}
    for domain in ["spatial","dct"]:
        mask=(manifest.domain==domain)&(manifest.split=="train")
        train_all=manifest.loc[mask].copy()
        idx=balanced_cover_indices(train_all,cfg["seed"]); train=manifest.loc[idx]
        if train.label.nunique()<2: raise ValueError(f"Training split for {domain} lacks both classes")
        started=time.perf_counter(); search=fit_svm(X[idx],train.label.to_numpy(),train.cover_id.to_numpy(),cfg["svm"]["C_grid"],cfg["svm"]["gamma_grid"],cfg["svm"]["cv_folds"],a.n_jobs); elapsed=time.perf_counter()-started
        joblib.dump(search.best_estimator_,models/f"svm_{domain}.joblib")
        valid=(manifest.domain==domain)&(manifest.split=="val"); vidx=np.flatnonzero(valid.to_numpy()); v=manifest.iloc[vidx]
        auc=float(roc_auc_score(v.label,search.best_estimator_.decision_function(X[vidx]))) if v.label.nunique()==2 else float("nan")
        p40=v[(v.label==0)|np.isclose(v.payload,.40)]; p40idx=p40.index.to_numpy()
        auc40=float(roc_auc_score(p40.label,search.best_estimator_.decision_function(X[p40idx]))) if p40.label.nunique()==2 else float("nan")
        info[domain]={"best_params":search.best_params_,"cv_auc":float(search.best_score_),"validation_auc":auc,"validation_auc_payload_40":auc40,"training_seconds":elapsed}
    with (root/"results/svm_training.json").open("w",encoding="utf-8") as f: json.dump(info,f,indent=2)
    print(f"Phase 6 SVM complete: {info}")


if __name__=="__main__": main()
