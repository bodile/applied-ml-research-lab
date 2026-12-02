UV ?= uv
RUN = $(UV) run --locked --offline --no-sync

export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export BLIS_NUM_THREADS := 1
export MPLCONFIGDIR := $(CURDIR)/.mplconfig
export PYTHONHASHSEED := 0

.PHONY: demo check study rebuild

demo:
	$(RUN) aml-lab run --config configs/smoke.yaml

study:
	$(RUN) aml-lab run --config configs/study.yaml --output artifacts/study

check:
	$(UV) lock --check --offline
	$(RUN) ruff check .
	$(RUN) ruff format --check .
	$(RUN) pytest -q

rebuild:
	$(RUN) aml-lab rebuild artifacts/study --output artifacts/rebuilt-study
