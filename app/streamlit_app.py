"""Interactive CPU steganalysis demo."""
from __future__ import annotations

import sys
import json
from pathlib import Path
import uuid

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from steg.data_prep import descriptors
from steg.features import dct_features,pad_feature_vector,spatial_features
from steg.rs import rs_estimate,rs_estimate_window
from steg.spa import spa_estimate


@st.cache_resource
def models():
    return {"spatial":joblib.load(ROOT/"models/svm_spatial.joblib"),"dct":joblib.load(ROOT/"models/svm_dct.joblib"),
            "logreg_spatial":joblib.load(ROOT/"models/fusion_spatial_logreg.joblib"),"logreg_dct":joblib.load(ROOT/"models/fusion_dct_logreg.joblib"),
            "thresholds":json.loads((ROOT/"models/thresholds.json").read_text(encoding="utf-8"))}


st.set_page_config(page_title="Steganalysis Fusion",layout="wide")
st.title("Image steganalysis with detector fusion")
st.caption("Research demo for grayscale images. Results are most reliable on never-compressed covers similar to the training source.")
source_choice=st.selectbox("Image source",["Upload an image","Bundled clean sample","Bundled stego sample"])
upload=st.file_uploader("Upload a PNG, BMP, or JPEG image",type=["png","bmp","jpg","jpeg"]) if source_choice=="Upload an image" else None
sample_path=ROOT/"app/samples"/("clean.png" if source_choice=="Bundled clean sample" else "stego_sequential.png") if source_choice!="Upload an image" else None
show_heat=st.toggle("Show sliding-window RS heatmap",False)
if upload or sample_path:
    image=Image.open(upload if upload else sample_path); is_color=image.mode not in {"L","1"}; gray=np.asarray(image.convert("L"),dtype=np.uint8)
    filename=upload.name if upload else sample_path.name
    domain="dct" if filename.lower().endswith((".jpg",".jpeg")) else "spatial"
    if is_color: st.info("Color image converted to grayscale for analysis.")
    try:
        loaded=models(); svm=loaded[domain]
        if domain=="dct":
            upload.seek(0) if upload else None
            temporary=ROOT/"results"/f"demo_{uuid.uuid4().hex}.jpg"
            temporary.write_bytes(upload.getvalue() if upload else sample_path.read_bytes())
            feat=dct_features(temporary)
            temporary.unlink(missing_ok=True)
        else: feat=spatial_features(gray)
        feat=pad_feature_vector(feat,svm.n_features_in_)
        svm_score=float(svm.decision_function(feat.reshape(1,-1))[0]); rs,details=rs_estimate(gray,return_details=True); spa=float(spa_estimate(gray)); ctx=descriptors(gray)
        rs_sep=abs(details["dn0"]-details["d0"])
        row=np.array([[svm_score,rs,spa,details["d0"],details["d1"],details["dn0"],details["dn1"],rs_sep,ctx["mean_grad"],ctx["lap_var"],ctx["entropy"]]])
        meta=loaded[f"logreg_{domain}"]; probability=float(meta.predict_proba(row)[0,1]); verdict="Stego" if probability>=.5 else "Clean"
        st.subheader(f"Fusion verdict: {verdict}"); st.metric("Estimated stego probability",f"{probability:.1%}"); st.progress(min(1,max(0,probability)))
        st.dataframe(pd.DataFrame({"Detector":["RS estimate","SPA estimate","SVM score","Fusion probability"],"Output":[rs,spa,svm_score,probability]}),hide_index=True)
        threshold=loaded["thresholds"][domain]
        st.bar_chart(pd.DataFrame({"score":[rs,spa,svm_score],"threshold":[threshold["rs_est"],threshold["spa_est"],threshold["svm_score"]]},index=["RS","SPA","SVM"]))
        if show_heat:
            heat=rs_estimate_window(gray); st.image(heat,caption="Local RS message-length estimates",use_container_width=True)
        with st.expander("How to read this"):
            st.write("The detector scores are learned or estimated from grayscale image statistics. The model is a research prototype and may be unreliable on images with a different source or processing history.")
    except Exception as exc:
        st.error(f"Could not analyze this image: {type(exc).__name__}: {exc}")
