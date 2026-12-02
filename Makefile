PY ?= python

.PHONY: install test calibrate ablations robustness figures report demo all

install:
	$(PY) -m pip install -e ".[dev,video]"

test:
	$(PY) -m pytest -q

calibrate:
	$(PY) scripts/calibrateSensors.py --config configs/experiments.yaml

ablations:
	$(PY) scripts/runAblations.py --config configs/experiments.yaml

robustness:
	$(PY) scripts/runRobustness.py --config configs/experiments.yaml

figures:
	$(PY) scripts/generateFigures.py --input results/experiments/

report:
	$(PY) scripts/generateReport.py

demo:
	$(PY) scripts/runSimulation.py --scenario contradictory --seed 42

all: calibrate ablations robustness figures report
