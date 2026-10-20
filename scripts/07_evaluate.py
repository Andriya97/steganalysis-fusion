"""Evaluate detector metrics, slices, confidence intervals, and report tables."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_auc_score

from steg.config import load_config
from steg.evaluate import grouped_bootstrap_auc, metrics

SCORES=["rs_est","spa_est","svm_score","fusion_logreg","fusion_gboost","fusion_mean","fusion_max","fusion_majority"]


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="config.yaml"); parser.add_argument("--smoke",action="store_true"); a=parser.parse_args()
    cfg=load_config(a.config); root=cfg["project_root"]; data=pd.read_csv(root/"results/fusion_predictions.csv"); outdir=root/"results/figures"; outdir.mkdir(parents=True,exist_ok=True)
    bootstrap_n=min(int(cfg["eval"]["bootstrap_n"]),100) if a.smoke else int(cfg["eval"]["bootstrap_n"])
    test=data[data.split=="test"].copy()
    if not test.empty:
        test["noise_tercile"]=test.groupby("domain").mean_grad.transform(lambda s: pd.qcut(s.rank(method="first"),3,labels=["low","mid","high"]))
    paired=[]
    for domain,domain_rows in test.groupby("domain"):
        clean=domain_rows[domain_rows.label==0]
        for payload in sorted(domain_rows.loc[domain_rows.label==1,"payload"].unique()):
            positive=domain_rows[(domain_rows.label==1)&np.isclose(domain_rows.payload,payload)]
            common=set(clean.cover_id)&set(positive.cover_id)
            if common:
                paired.extend([clean[clean.cover_id.isin(common)].assign(payload=payload),
                               positive[positive.cover_id.isin(common)]])
    paired_test=pd.concat(paired,ignore_index=True) if paired else test.iloc[:0].copy()
    rows=[]
    for (domain,payload),group in paired_test.groupby(["domain","payload"]):
        if group.label.nunique()<2: continue
        for score in SCORES:
            if score not in group: continue
            vals=group[score].replace([np.inf,-np.inf],np.nan); keep=vals.notna()
            if keep.sum()<2: continue
            g=group.loc[keep]; values=vals[keep].to_numpy()
            threshold_col=f"threshold_{score}"
            if score=="fusion_majority": threshold=2
            elif threshold_col in g: threshold=float(g[threshold_col].iloc[0])
            elif score in {"fusion_logreg","fusion_gboost"}: threshold=.5
            else: threshold=0.0
            result=metrics(g.label,values,threshold,cfg["eval"]["fpr_target"])
            low,high=grouped_bootstrap_auc(g.label,values,g.cover_id,bootstrap_n,cfg["seed"])
            runtime_map={"rs_est":"runtime_rs","spa_est":"runtime_spa",
                         "svm_score":"feature_runtime","fusion_logreg":"feature_runtime",
                         "fusion_gboost":"feature_runtime","fusion_mean":"feature_runtime",
                         "fusion_max":"feature_runtime","fusion_majority":"feature_runtime"}
            runtime=np.nanmean(g[runtime_map.get(score,"feature_runtime")])
            if score not in {"rs_est","spa_est"}: runtime+=float(np.nanmean(g.runtime_svm))
            if score in {"fusion_mean","fusion_max","fusion_majority"}: runtime+=float(np.nanmean(g.runtime_rs)+np.nanmean(g.runtime_spa))
            if score in {"fusion_logreg","fusion_gboost"}: runtime+=float(np.nanmean(g[f"runtime_{score}"]))
            rows.append({"detector":score,"domain":domain,"payload":payload,**result,"auc_ci_low":low,"auc_ci_high":high,"mean_runtime":float(runtime)})
    table=pd.DataFrame(rows); table.to_csv(root/"results/T1_main_benchmark.csv",index=False)
    # Feature-group ablations use the same held-out examples as the main table.
    ablation_rows=[]
    for (domain,payload),group in paired_test.groupby(["domain","payload"]):
        if group.label.nunique()<2: continue
        baseline=float(roc_auc_score(group.label,group.fusion_logreg))
        for ablation in ["no_rs","no_spa","no_svm","no_context"]:
            col=f"ablation_{ablation}"
            if col in group:
                auc=float(roc_auc_score(group.label,group[col]))
                ablation_rows.append({"domain":domain,"payload":payload,"ablation":ablation,"roc_auc":auc,"baseline_auc":baseline,"delta_auc":auc-baseline})
    pd.DataFrame(ablation_rows).to_csv(root/"results/T4_ablation.csv",index=False)
    # Grouped content and noise slices.
    slice_frames=[paired_test.assign(slice="content",slice_value=paired_test.content_label.astype(str)),
                  paired_test.assign(slice="noise",slice_value=paired_test.noise_tercile.astype(str))]
    slice_rows=[]
    for (domain,payload,slice_name,slice_value),group in pd.concat(slice_frames).groupby(["domain","payload","slice","slice_value"]):
        if group.label.nunique()<2: continue
        for score in SCORES:
            if score not in group: continue
            vals=group[score].replace([np.inf,-np.inf],np.nan); keep=vals.notna()
            if keep.sum()<2: continue
            g=group.loc[keep]; tc=f"threshold_{score}"
            threshold=float(g[tc].iloc[0]) if tc in g else (2 if score=="fusion_majority" else .5 if score in {"fusion_logreg","fusion_gboost"} else 0)
            slice_rows.append({"domain":domain,"payload":payload,"slice":slice_name,"slice_value":str(slice_value),"detector":score,**metrics(g.label,vals[keep],threshold,cfg["eval"]["fpr_target"])})
    pd.DataFrame(slice_rows).to_csv(root/"results/T7_slices.csv",index=False)
    # Report only measured per-image inference and training costs.
    runtime_rows=[]
    runtime_cols={"RS":"runtime_rs","SPA":"runtime_spa","SVM features":"feature_runtime","SVM inference":"runtime_svm","Fusion logistic":"runtime_fusion_logreg","Fusion gradient boost":"runtime_fusion_gboost"}
    for detector,col in runtime_cols.items():
        if col in data:
            for domain,g in data[data.split=="test"].groupby("domain"):
                runtime_rows.append({"detector":detector,"domain":domain,"mean_seconds_per_image":float(g[col].mean()),"training_seconds":np.nan})
    for domain,g in data[data.split=="test"].groupby("domain"):
        baseline_time=g[["runtime_rs","runtime_spa","feature_runtime","runtime_svm"]].sum(axis=1).mean()
        runtime_rows.append({"detector":"Rule fusion total","domain":domain,"mean_seconds_per_image":float(baseline_time),"training_seconds":np.nan})
        for kind in ["logreg","gboost"]:
            col=f"runtime_fusion_{kind}"
            if col in g:
                runtime_rows.append({"detector":f"Fusion {kind} total","domain":domain,"mean_seconds_per_image":float(baseline_time+g[col].mean()),"training_seconds":np.nan})
    train_json=root/"results/svm_training.json"
    if train_json.exists():
        import json
        info=json.loads(train_json.read_text(encoding="utf-8"))
        for domain,details in info.items(): runtime_rows.append({"detector":"SVM fit","domain":domain,"mean_seconds_per_image":np.nan,"training_seconds":details["training_seconds"]})
    fusion_json=root/"results/fusion_training.json"
    if fusion_json.exists():
        import json
        info=json.loads(fusion_json.read_text(encoding="utf-8"))
        for key,value in info.get("training_seconds",{}).items(): runtime_rows.append({"detector":f"Fusion {key}","domain":key.split("_")[0],"mean_seconds_per_image":np.nan,"training_seconds":value})
        for domain,value in info.get("nested_svm_oof_seconds",{}).items(): runtime_rows.append({"detector":"Nested SVM OOF","domain":domain,"mean_seconds_per_image":np.nan,"training_seconds":value})
    pd.DataFrame(runtime_rows).to_csv(root/"results/T5_runtime.csv",index=False)
    # Estimator error table on test payload slices.
    evaldf=paired_test[paired_test.domain=="spatial"]
    if not evaldf.empty:
        er=[]
        for (payload,detector),g in [(key,g) for payload,gp in evaldf.groupby("payload") for key,g in [((payload,d),gp) for d in ["rs_est","spa_est"]]]:
            error=g[detector]-g.payload
            er.append({"payload":payload,"detector":detector,"mae":float(np.nanmean(np.abs(error))),"bias":float(np.nanmean(error))})
        pd.DataFrame(er).to_csv(root/"results/T2_estimator_accuracy.csv",index=False)
    # One ROC panel per domain/payload. Every curve comes from actual predictions.
    for (domain,payload),group in paired_test.groupby(["domain","payload"]):
        if group.label.nunique()<2: continue
        fig,ax=plt.subplots(figsize=(6,5))
        for score in SCORES:
            if score in group:
                keep=group[score].replace([np.inf,-np.inf],np.nan).notna()
                if keep.sum()>1 and group.loc[keep,"label"].nunique()==2: RocCurveDisplay.from_predictions(group.loc[keep,"label"],group.loc[keep,score],name=score,ax=ax)
        ax.set_title(f"{domain.upper()} detection, payload {payload:.0%}"); fig.tight_layout(); fig.savefig(outdir/f"F1_roc_{domain}_{int(payload*100):02d}.png",dpi=200); plt.close(fig)
    print(f"Phase 9 complete: {len(table)} benchmark rows saved")


if __name__=="__main__": main()
