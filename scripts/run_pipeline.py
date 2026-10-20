"""Run the reproducible pipeline phases in dependency order."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--config",default="config.yaml"); parser.add_argument("--smoke",action="store_true"); parser.add_argument("--n-jobs",type=int,default=1); a=parser.parse_args()
    root=Path(__file__).resolve().parents[1]; env=os.environ.copy(); env["PYTHONPATH"]=str(root/"src")+os.pathsep+env.get("PYTHONPATH","")
    phases=["01_prepare_covers.py","02_generate_dataset.py","03_run_statistical_detectors.py","04_extract_features.py","05_train_svm.py","06_train_fusion.py","08_external_test.py","07_evaluate.py","09_robustness.py","10_make_figures.py","11_write_summary.py"]
    for script in phases:
        command=[sys.executable,str(root/"scripts"/script),"--config",a.config]
        if a.smoke and script!="11_write_summary.py": command.append("--smoke")
        if script=="08_external_test.py": command += ["--n-covers",str(10 if a.smoke else 100)]
        if script in {"02_generate_dataset.py","03_run_statistical_detectors.py","04_extract_features.py","05_train_svm.py"}: command += ["--n-jobs",str(a.n_jobs)]
        print(f"Running {script} ...",flush=True)
        subprocess.run(command,cwd=root,env=env,check=True)


if __name__=="__main__": main()
