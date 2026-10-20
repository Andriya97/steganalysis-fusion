"""Evaluate third-party Stegano LSB embedding on held-out covers without retraining."""
from __future__ import annotations

import argparse
import hashlib
import json
import string

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

from steg.config import load_config
from steg.data_prep import descriptors
from steg.features import spatial_features
from steg.rs import rs_estimate
from steg.spa import spa_estimate
from steg.utils import read_gray


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="config.yaml"); parser.add_argument("--n-covers",type=int,default=100); parser.add_argument("--smoke",action="store_true"); a=parser.parse_args()
    try:
        from stegano import lsb
    except ImportError as exc:
        raise SystemExit("External tool unavailable. Install stegano from requirements.txt and rerun.") from exc
    cfg=load_config(a.config); root=cfg["project_root"]; covers=pd.read_csv(root/"data/splits.csv"); covers=covers[covers.split=="test"].head(a.n_covers)
    model=joblib.load(root/"models/svm_spatial.joblib"); meta=joblib.load(root/"models/fusion_spatial_logreg.joblib")
    calibration=np.load(root/"models/fusion_spatial_calibration.npz"); thresholds=json.loads((root/"models/thresholds.json").read_text(encoding="utf-8"))["spatial"]
    external=root/cfg["paths"]["external"]; external.mkdir(parents=True,exist_ok=True); predictions=[]; labels=[]
    payloads=cfg["data"]["payloads"]
    for item in covers.itertuples(index=False):
        source=root/cfg["paths"]["covers"]/f"{item.cover_id}.png"; image=read_gray(source)
        clean={"cover_id":item.cover_id,"domain":"spatial","payload":0.0,"label":0,"source":"external","seed":0,"file_path":str(source.relative_to(root))}
        variants=[(source,clean)]
        for payload in payloads:
            # Approximate target rate with the number of secret bits; Stegano's metadata adds a small fixed overhead.
            bit_count=max(16,int(round(payload*image.size)))
            seed=int.from_bytes(hashlib.sha256(f"{cfg['seed']}|{item.cover_id}|{payload:.4f}".encode()).digest()[:4],"little")
            rng=np.random.default_rng(seed); alphabet=np.array(list(string.ascii_letters+string.digits))
            secret="".join(rng.choice(alphabet,size=(bit_count+7)//8).tolist())
            try:
                stego=lsb.hide(Image.fromarray(image),secret,auto_convert_rgb=True)
                path=external/f"{item.cover_id}_p{int(payload*100):02d}.png"; stego.save(path)
            except Exception as exc:
                (root/"results/failed_files.csv").parent.mkdir(parents=True,exist_ok=True)
                with (root/"results/failed_files.csv").open("a",encoding="utf-8") as out: out.write(f'"{item.cover_id}","external",{payload},"{type(exc).__name__}: {exc}"\n')
                continue
            variants.append((source,{**clean,"payload":payload}))
            variants.append((path,{"cover_id":item.cover_id,"domain":"spatial","payload":payload,"label":1,"source":"external","seed":seed,"file_path":str(path.relative_to(root))}))
        for path,record in variants:
            array=read_gray(path); svm=float(model.decision_function(spatial_features(array).reshape(1,-1))[0]); rs=float(rs_estimate(array)); spa=float(spa_estimate(array)); context=descriptors(array)
            Z=np.array([[svm,rs,spa,0,0,0,0,0,context["mean_grad"],context["lap_var"],context["entropy"]]])
            probability=float(meta.predict_proba(Z)[0,1])
            z=(np.array([rs,spa,svm])-calibration["mean"])/np.where(calibration["std"]==0,1,calibration["std"])
            mean_score=float(z.mean()); max_score=float(z.max())
            majority=int(rs>=thresholds["rs_est"])+int(spa>=thresholds["spa_est"])+int(svm>=thresholds["svm_score"])
            predictions.append({**record,"rs_est":rs,"spa_est":spa,"svm_score":svm,"fusion_logreg":probability,
                                "fusion_mean":mean_score,"fusion_max":max_score,"fusion_majority":majority})
    result=pd.DataFrame(predictions); result.to_csv(root/"results/external_predictions.csv",index=False)
    master=pd.read_csv(root/"data/labels.csv")
    master=master[master.source!="external"]
    lookup=covers.set_index("cover_id").content_label.to_dict()
    external_labels=result.drop_duplicates(subset=["file_path","label"]).copy()
    extra=pd.DataFrame({"file_path":external_labels.file_path,"cover_id":external_labels.cover_id,
                        "split":"test","domain":"spatial","label":external_labels.label,
                        "payload":external_labels.payload,"content_label":external_labels.cover_id.map(lookup),
                        "source":"external","seed":external_labels.seed})
    pd.concat([master,extra],ignore_index=True).to_csv(root/"data/labels.csv",index=False)
    scores=[]
    for payload,g in result.groupby("payload"):
        if g.label.nunique()==2:
            scores.append({"source":"external_stegano","domain":"spatial","payload":payload,
                           "rs_auc":roc_auc_score(g.label,g.rs_est),"spa_auc":roc_auc_score(g.label,g.spa_est),
                           "svm_auc":roc_auc_score(g.label,g.svm_score),"fusion_auc":roc_auc_score(g.label,g.fusion_logreg),
                           "mean_fusion_auc":roc_auc_score(g.label,g.fusion_mean),"max_fusion_auc":roc_auc_score(g.label,g.fusion_max),
                           "majority_auc":roc_auc_score(g.label,g.fusion_majority),"n_covers":g.cover_id.nunique()})
    own=pd.read_csv(root/"results/fusion_predictions.csv")
    own=own[(own.domain=="spatial")&(own.split=="test")&own.cover_id.isin(covers.cover_id)]
    clean=own[own.label==0]
    for payload in payloads:
        stego=own[(own.label==1)&np.isclose(own.payload,payload)].copy(); negatives=clean.copy(); negatives["payload"]=payload
        matched=pd.concat([negatives,stego],ignore_index=True)
        if matched.label.nunique()==2:
            scores.append({"source":"own_embedder","domain":"spatial","payload":payload,
                           "rs_auc":roc_auc_score(matched.label,matched.rs_est),"spa_auc":roc_auc_score(matched.label,matched.spa_est),
                           "svm_auc":roc_auc_score(matched.label,matched.svm_score),"fusion_auc":roc_auc_score(matched.label,matched.fusion_logreg),
                           "mean_fusion_auc":roc_auc_score(matched.label,matched.fusion_mean),"max_fusion_auc":roc_auc_score(matched.label,matched.fusion_max),
                           "majority_auc":roc_auc_score(matched.label,matched.fusion_majority),"n_covers":matched.cover_id.nunique()})
    pd.DataFrame(scores).to_csv(root/"results/T3_generalization.csv",index=False)
    assumptions=root/"docs/ASSUMPTIONS.md"
    with assumptions.open("a",encoding="utf-8") as out: out.write("\n- External embedder: Python package `stegano.lsb` (version recorded in requirements.txt); external test limited to spatial PNG LSB and uses an approximate payload based on secret byte length. The image-embedded text marker adds implementation overhead.\n")
    print(f"Phase 8 complete: {len(scores)} external payload slices; covers={result.cover_id.nunique()}")


if __name__=="__main__": main()
