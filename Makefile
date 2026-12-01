# Thin wrapper around tasks.py (single source of truth, also usable on Windows without make).
#   make train MODEL=B        make all FAST=1
PY    ?= uv run python
MODEL ?= A
FAST  ?= 0
ARGS   = --model $(MODEL) $(if $(filter 1,$(FAST)),--fast,)

.PHONY: setup lint format typecheck test data train eval figures api web all clean

setup lint format typecheck test data train eval figures api web all clean:
	$(PY) tasks.py $@ $(ARGS)
