"""Train leakage-safe meta-detectors and rule-based fusion baselines."""
from __future__ import annotations

import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from steg.config import load_config
from steg.data_selection import balanced_cover_indices
from steg.fusion import make_meta, nested_group_oof_svm


BASE_INPUTS=["rs_est","spa_est","d0","d1","dn0","dn1","rs_sep","mean_grad","lap_var","entropy"]


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="config.yaml"); parser.add_argument("--smoke",action="store_true"); a=parser.parse_args()
    cfg=load_config(a.config); root=cfg["project_root"]; manifest=pd.read_csv(root/"data/features_manifest.csv"); X=np.load(root/"data/features.npz")["X"]
    stat=pd.read_csv(root/"results/stat_detectors.csv"); manifest=manifest.merge(stat,on="file_path",how="left",validate="one_to_one")
    manifest["rs_sep"]=(manifest.dn0-manifest.d0).abs()
    preds=[]; importance_rows=[]; fusion_fit_times={}; oof_times={}; validation_auc={}; models=root/cfg["paths"]["models"]
    for domain in ["spatial","dct"]:
        svm=joblib.load(models/f"svm_{domain}.joblib")
        dmask=manifest.domain.eq(domain).to_numpy(); tr_mask=dmask & manifest.split.eq("train").to_numpy(); va_mask=dmask & manifest.split.eq("val").to_numpy(); te_mask=dmask & manifest.split.eq("test").to_numpy()
        train_all=manifest.loc[tr_mask].copy(); ti=balanced_cover_indices(train_all,cfg["seed"]); train=manifest.loc[ti]
        oof_started=time.perf_counter()
        oof=nested_group_oof_svm(X[ti],train.label.to_numpy(),train.cover_id.to_numpy(),
                                  cfg["svm"]["C_grid"],cfg["svm"]["gamma_grid"],
                                  cfg["fusion"]["cv_folds"],1)
        oof_times[domain]=time.perf_counter()-oof_started
        valid_idx=np.flatnonzero(va_mask); test_idx=np.flatnonzero(te_mask)
        svm_scores={"train":oof}
        svm_runtime={}
        for split_name,indices in [("val",valid_idx),("test",test_idx)]:
            started=time.perf_counter(); svm_scores[split_name]=svm.decision_function(X[indices]); svm_runtime[split_name]=(time.perf_counter()-started)/max(1,len(indices))
        split_data={"train":ti,"val":valid_idx,"test":test_idx}
        thresholds={}
        # Empirical 1% clean thresholds are selected only on validation covers.
        v=manifest.iloc[valid_idx]; vc=(v.label.to_numpy()==0)
        for col in ["rs_est","spa_est"]:
            vals=v.loc[vc,col].replace([np.inf,-np.inf],np.nan).dropna().to_numpy()
            thresholds[col]=float(np.quantile(vals,.99)) if len(vals) else 0.0
        svm_clean=svm_scores["val"][vc]; thresholds["svm_score"]=float(np.quantile(svm_clean,.99)) if len(svm_clean) else 0.0
        for key, indices in split_data.items():
            frame=manifest.iloc[indices].copy(); frame["svm_score"]=svm_scores[key]
            frame["runtime_svm"] = svm_runtime.get(key,np.nan)
            for col in BASE_INPUTS:
                if col not in frame: frame[col]=0.0
            safe_inputs=frame[BASE_INPUTS].replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy()
            Z=np.column_stack([frame["svm_score"].to_numpy(),safe_inputs])
            if key=="train":
                y=frame.label.to_numpy()
                meta_train_Z,meta_train_y=Z,y
                feature_names=["svm_score"]+BASE_INPUTS
                groups={"no_rs":["svm_score","spa_est","mean_grad","lap_var","entropy"],
                        "no_spa":["svm_score","rs_est","d0","d1","dn0","dn1","rs_sep","mean_grad","lap_var","entropy"],
                        "no_svm":[c for c in BASE_INPUTS],
                        "no_context":["svm_score","rs_est","spa_est","d0","d1","dn0","dn1","rs_sep"]}
                ablation_models={}
                for ablation,cols in groups.items():
                    selected=[feature_names.index(c) for c in cols]
                    fitted=make_meta("logreg").fit(Z[:,selected],y)
                    joblib.dump((cols,fitted),models/f"ablation_{domain}_{ablation}.joblib")
                # Score calibration from training data for mean/max rule baselines.
                score_cols=["rs_est","spa_est","svm_score"]
                zmean=frame[score_cols].mean().to_numpy(); zstd=frame[score_cols].std().replace(0,1).to_numpy()
                np.savez(models/f"fusion_{domain}_calibration.npz",mean=zmean,std=zstd)
                continue
            for kind in cfg["fusion"]["meta_learners"]:
                model_path=models/f"fusion_{domain}_{kind}.joblib"
                if key=="val":
                    candidates=[]
                    if kind=="logreg":
                        for c in [0.1,1.0,10.0]:
                            candidate=make_meta(kind); candidate.steps[-1][1].set_params(C=c)
                            candidates.append((candidate,{"C":c}))
                    else:
                        for learning_rate in [0.05,0.1]:
                            for n_estimators in [50,100]:
                                candidate=make_meta(kind); candidate.set_params(learning_rate=learning_rate,n_estimators=n_estimators)
                                candidates.append((candidate,{"learning_rate":learning_rate,"n_estimators":n_estimators}))
                    fitted=[]; fit_elapsed=0.0
                    for candidate,params in candidates:
                        fit_started=time.perf_counter()
                        candidate.fit(meta_train_Z,meta_train_y)
                        fit_elapsed+=time.perf_counter()-fit_started
                        auc=float(roc_auc_score(frame.label,candidate.predict_proba(Z)[:,1]))
                        fitted.append((auc,candidate,params))
                    best_auc,model,best_params=max(fitted,key=lambda item:item[0])
                    joblib.dump(model,model_path); validation_auc[f"{domain}_{kind}"]={"validation_auc":best_auc,"best_params":best_params}
                    fusion_fit_times[f"{domain}_{kind}"]=fit_elapsed
                    estimator=model.steps[-1][1] if hasattr(model,"steps") else model
                    if hasattr(estimator,"coef_"):
                        importance=np.asarray(estimator.coef_).reshape(-1,len(feature_names))[0]
                    else:
                        importance=np.asarray(estimator.feature_importances_)
                    importance_rows.extend({"domain":domain,"model":kind,"feature":name,"importance":float(value)} for name,value in zip(feature_names,importance))
                else:
                    model=joblib.load(model_path)
                fusion_started=time.perf_counter()
                frame[f"fusion_{kind}"]=model.predict_proba(Z)[:,1]
                frame[f"runtime_fusion_{kind}"]=(time.perf_counter()-fusion_started)/max(1,len(frame))
            feature_names=["svm_score"]+BASE_INPUTS
            for ablation in ["no_rs","no_spa","no_svm","no_context"]:
                cols,model=joblib.load(models/f"ablation_{domain}_{ablation}.joblib")
                selected=[feature_names.index(c) for c in cols]
                frame[f"ablation_{ablation}"]=model.predict_proba(Z[:,selected])[:,1]
            cal=np.load(models/f"fusion_{domain}_calibration.npz"); base=frame[["rs_est","spa_est","svm_score"]].replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy()
            z=(base-cal["mean"])/np.where(cal["std"]==0,1,cal["std"])
            frame["fusion_mean"]=z.mean(axis=1); frame["fusion_max"]=z.max(axis=1)
            frame["fusion_majority"]=((frame.rs_est>=thresholds["rs_est"]).astype(int)+(frame.spa_est>=thresholds["spa_est"]).astype(int)+(frame.svm_score>=thresholds["svm_score"]).astype(int))
            if key=="val":
                clean=frame.label.eq(0)
                thresholds["fusion_mean"]=float(np.quantile(frame.loc[clean,"fusion_mean"],.99))
                thresholds["fusion_max"]=float(np.quantile(frame.loc[clean,"fusion_max"],.99))
                for kind in cfg["fusion"]["meta_learners"]:
                    thresholds[f"fusion_{kind}"]=float(np.quantile(frame.loc[clean,f"fusion_{kind}"],.99))
            for col,threshold in thresholds.items(): frame[f"threshold_{col}"]=threshold
            frame["split"]=key
            preds.append(frame)
        # Save per-domain validation thresholds.
        import json
        path=models/"thresholds.json"; old=json.loads(path.read_text()) if path.exists() else {}
        old[domain]=thresholds; path.write_text(json.dumps(old,indent=2),encoding="utf-8")
    pd.DataFrame(importance_rows).to_csv(root/"results/fusion_importance.csv",index=False)
    (root/"results/fusion_training.json").write_text(__import__("json").dumps({"validation_selection":validation_auc,"training_seconds":fusion_fit_times,"nested_svm_oof_seconds":oof_times},indent=2),encoding="utf-8")
    result=pd.concat(preds,ignore_index=True)
    result.to_csv(root/"results/fusion_predictions.csv",index=False)
    print(f"Phase 7 complete: {len(result)} validation/test predictions; meta scores={cfg['fusion']['meta_learners']}")


if __name__=="__main__": main()
