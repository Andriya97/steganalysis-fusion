# Comparative Image Steganalysis with a Fusion Meta-Detector

CPU-only project comparing RS analysis, Sample Pair Analysis (SPA), handcrafted-feature SVMs, and a reliability-aware stacking detector for spatial LSB and JPEG coefficient embedding.

## Setup

Python 3.10+ is required. Create an environment, install the pinned dependencies, and install this package in editable mode:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
```

Fetch and unpack BOSSbase 1.01 PGM images with `python scripts/00_prepare_dataset.py --download`, or place the PGM files under `data/raw_covers/` yourself. The archive comes from [Binghamton University DDE](https://dde.binghamton.edu/download/). The saved run used 2,000 CRC-verified images selected by filename from 2,227 complete records in an official ZIP prefix; because the full archive was not downloaded, this is not guaranteed to be the canonical first 2,000 filenames from the entire dataset. Supply the full archive with `--archive <path>` to reproduce that canonical subset. Confirm dataset terms before redistribution; this repository does not redistribute the archive.

## Run

```powershell
python scripts/run_pipeline.py --smoke --n-jobs 1
python scripts/run_pipeline.py --n-jobs 1
streamlit run app/streamlit_app.py
python -m pytest -q
```

For individual phases, run scripts `01_prepare_covers.py` through `10_make_figures.py` in numeric order. `config.yaml` contains seeds, sample counts, payloads, and detector settings. `--smoke` uses 50 covers. Results are written to `results/`; fitted estimators are in `models/`.

## Outputs and reproducibility

`results/T1_main_benchmark.csv` contains the principal test metrics; `T2_estimator_accuracy.csv` contains estimator error. Additional result tables and figures are generated from executed runs. The test split is not used to fit detectors. The fusion learner receives out-of-fold SVM scores with GroupKFold groups defined by cover ID.

The external-embedding experiment uses the third-party Stegano package and is run as part of the pipeline. Its spatial LSB embedder tests implementation mismatch within the same broad embedding family. Check `docs/ASSUMPTIONS.md` for the dependency license, verified environment details, and known gates. Never treat the illustrative scope in this README as measured results.

## Text message demo

The app's **Hide / reveal message** tab can embed UTF-8 text into a grayscale PNG using the project's framed sequential-LSB demo format. Download the PNG, select **Reveal a message**, and upload that file to recover it. This is compatible only with images made by this tool; the detector's older random-bit benchmark samples do not contain recoverable text. The demo is educational and does not provide encryption or secure steganography.
