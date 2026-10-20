"""Create estimator validation and RS heatmap figures from actual data."""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay

from steg.config import load_config
from steg.embed_lsb import embed_lsb
from steg.rs import rs_estimate, rs_estimate_window
from steg.spa import spa_estimate
from steg.utils import read_gray


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="config.yaml"); parser.add_argument("--smoke",action="store_true"); a=parser.parse_args()
    cfg=load_config(a.config); root=cfg["project_root"]; figdir=root/"results/figures"; figdir.mkdir(parents=True,exist_ok=True)
    covers=sorted((root/cfg["paths"]["covers"]).glob("*.png"))[:20]
    rows=[]
    for path in covers:
        image=read_gray(path)
        for payload in np.linspace(0,1,21):
            stego=embed_lsb(image,float(payload),cfg["seed"],"random")
            rows.append({"cover_id":path.stem,"payload":payload,"rs_est":rs_estimate(stego),"spa_est":spa_estimate(stego)})
    result=pd.DataFrame(rows); result.to_csv(root/"results/estimator_validation.csv",index=False)
    fig,ax=plt.subplots(figsize=(6,5))
    for col in ["rs_est","spa_est"]:
        grouped=result.groupby("payload")[col].mean(); ax.plot(grouped.index,grouped.values,label=col)
    ax.plot([0,1],[0,1],"k--",label="ideal"); ax.set(xlabel="Actual payload",ylabel="Estimated payload",title="Estimator validation on project covers"); ax.legend(); fig.tight_layout(); fig.savefig(figdir/"F2_estimator_validation.png",dpi=200); plt.close(fig)
    # Validate and visualize a known sequential embedding region.
    image=read_gray(covers[0]); stego=embed_lsb(image,.25,cfg["seed"],"sequential"); heat=rs_estimate_window(stego)
    fig,ax=plt.subplots(figsize=(7,6)); ax.imshow(stego,cmap="gray"); ax.imshow(heat,cmap="magma",alpha=.5,extent=(0,stego.shape[1],stego.shape[0],0),interpolation="nearest"); ax.set_title("Sliding-window RS estimate (sequential LSB)"); fig.tight_layout(); fig.savefig(figdir/"F9_rs_heatmap_example.png",dpi=200); plt.close(fig)
    # Bundle actual clean/stego demo images based on one project cover.
    sample=root/"app/samples"; sample.mkdir(parents=True,exist_ok=True)
    from PIL import Image
    Image.fromarray(image).save(sample/"clean.png"); Image.fromarray(stego).save(sample/"stego_sequential.png")
    # Additional report figures are generated from the evaluation tables.
    t1=root/"results/T1_main_benchmark.csv"
    if t1.exists():
        table=pd.read_csv(t1); fig,ax=plt.subplots(figsize=(7,5))
        for (detector,domain),g in table.groupby(["detector","domain"]): ax.plot(g.payload,g.roc_auc,marker="o",label=f"{detector} ({domain})")
        ax.set(xlabel="Payload",ylabel="ROC-AUC",title="AUC versus payload"); ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(figdir/"F3_auc_vs_payload.png",dpi=200); plt.close(fig)
    t3=root/"results/T3_generalization.csv"
    if t3.exists() and t3.stat().st_size>10:
        table=pd.read_csv(t3)
        if not table.empty:
            cols=[c for c in table if c.endswith("_auc")]; fig,ax=plt.subplots(figsize=(9,5)); table.set_index(["payload","source"])[cols].plot.bar(ax=ax); ax.set_ylabel("ROC-AUC"); ax.set_title("Own versus external embedding implementation"); fig.tight_layout(); fig.savefig(figdir/"F4_generalization.png",dpi=200); plt.close(fig)
    importance=root/"results/fusion_importance.csv"
    if importance.exists():
        table=pd.read_csv(importance); table[table.model=="logreg"].groupby("feature").importance.mean().sort_values().plot.barh(figsize=(7,6)); plt.title("Fusion logistic coefficients (standardized inputs)"); plt.tight_layout(); plt.savefig(figdir/"F5_fusion_importance.png",dpi=200); plt.close()
    predictions=root/"results/fusion_predictions.csv"
    if predictions.exists():
        data=pd.read_csv(predictions); data=data[data.split=="test"]
        for domain,g in data.groupby("domain"):
            if g.label.nunique()==2:
                threshold=float(g.threshold_fusion_logreg.iloc[0]); fig,ax=plt.subplots(figsize=(5,5)); ConfusionMatrixDisplay.from_predictions(g.label,(g.fusion_logreg>=threshold).astype(int),ax=ax); ax.set_title(f"{domain} fusion confusion matrix"); fig.tight_layout(); fig.savefig(figdir/f"F6_confusion_{domain}.png",dpi=200); plt.close(fig)
    if t1.exists():
        table=pd.read_csv(t1); fig,ax=plt.subplots(figsize=(7,5))
        for detector,g in table.groupby("detector"): ax.scatter(g.mean_runtime,g.roc_auc,label=detector)
        ax.set(xlabel="Detector runtime seconds per image",ylabel="ROC-AUC",title="Accuracy versus runtime"); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(figdir/"F7_runtime_scatter.png",dpi=200); plt.close(fig)
    robustness=root/"results/T6_robustness.csv"
    if robustness.exists():
        table=pd.read_csv(robustness).groupby(["domain","detector","transform"],as_index=False).roc_auc.mean()
        fig,ax=plt.subplots(figsize=(8,5))
        for (domain,detector),g in table.groupby(["domain","detector"]):
            g=g.sort_values("transform")
            ax.plot(g["transform"],g["roc_auc"],marker="o",label=f"{detector} ({domain})")
        ax.tick_params(axis="x",rotation=45); ax.set(ylabel="ROC-AUC",title="Robustness to image transformations"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(figdir/"F8_robustness.png",dpi=200); plt.close(fig)
    print(f"Phase 10 figures complete: validation rows={len(result)}")


if __name__=="__main__": main()
