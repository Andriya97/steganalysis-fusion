.PHONY: test smoke all data detect train fusion eval demo
PYTHON ?= python
test:
	$(PYTHON) -m pytest -q
smoke:
	$(PYTHON) scripts/run_pipeline.py --smoke
all:
	$(PYTHON) scripts/run_pipeline.py
data:
	$(PYTHON) scripts/01_prepare_covers.py
detect:
	$(PYTHON) scripts/03_run_statistical_detectors.py
train:
	$(PYTHON) scripts/05_train_svm.py
fusion:
	$(PYTHON) scripts/06_train_fusion.py
eval:
	$(PYTHON) scripts/07_evaluate.py
demo:
	streamlit run app/streamlit_app.py
