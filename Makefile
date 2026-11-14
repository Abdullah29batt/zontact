PYTHON ?= python

.PHONY: install data xg figures test all

install:          ## install pinned dependencies + the zontact package
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

data:             ## download StatsBomb Open Data into data/raw/
	$(PYTHON) data/download_data.py

xg: data          ## reproduce the xG evaluation -> reports/xg_metrics.json
	$(PYTHON) scripts/reproduce_xg.py

figures: data     ## regenerate docs/images/*.jpg
	$(PYTHON) scripts/make_figures.py

test:             ## run unit tests (+ regression test if data is downloaded)
	$(PYTHON) -m pytest -q

all: install xg figures test
