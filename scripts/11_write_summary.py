"""Write a concise results summary using generated CSV tables only."""
from __future__ import annotations

import argparse

import pandas as pd

from steg.config import load_config


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="config.yaml"); a=parser.parse_args()
    root=load_config(a.config)["project_root"]; table=pd.read_csv(root/"results/T1_main_benchmark.csv")
    lines=["# Results summary", "", "All numerical statements below are computed from the saved evaluation CSVs.", ""]
    if table.empty:
        lines.append("No eligible test metrics were present in the main benchmark table.")
    else:
        means=table.groupby("detector").roc_auc.mean().sort_values(ascending=False)
        lines += ["## Mean ROC-AUC across reported domain and payload slices", "", "| Detector | Mean ROC-AUC |", "|---|---:|"]
        lines += [f"| {name} | {value:.4f} |" for name,value in means.items()]
        rows=[]
        for (domain,payload),group in table.groupby(["domain","payload"]):
            best=group.loc[group.roc_auc.idxmax()]
            rows.append(f"- {domain}, {payload:.0%} payload: {best.detector} had the highest observed AUC ({best.roc_auc:.4f}).")
        lines += ["", "## Highest observed detector per slice", "", *rows]
    for filename in ["T3_generalization.csv","T4_ablation.csv","T5_runtime.csv","T6_robustness.csv","T7_slices.csv"]:
        path=root/"results"/filename
        lines += ["", f"## {filename}", "", f"Rows generated: {len(pd.read_csv(path)) if path.exists() else 0}."]
    nan_path=root/"results/detector_nan_rates.json"
    if nan_path.exists():
        import json
        rates=json.loads(nan_path.read_text(encoding="utf-8"))
        lines += ["", "## Statistical detector validity", "", f"RS undefined estimates: {rates['rs_nan_rate']:.3%}; SPA undefined estimates: {rates['spa_nan_rate']:.3%} across {rates['n_images']} processed images."]
    lines += ["", "## Reproducibility note", "", "This summary does not insert expected values or fill missing experiments. See `docs/ASSUMPTIONS.md` and the tables in `results/` for sample counts and experiment limits."]
    (root/"results/summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Generated results/summary.md from result CSVs")


if __name__=="__main__": main()
