# CALIBRE - one-command entry points. Requires Docker (or Python 3.11 for the local-* targets).
IMAGE ?= calibre:1.0.0
PORT  ?= 8000
PY    ?= python3.11

.PHONY: run serve test bench evaluate lock local-install local-run local-test local-serve clean

## run: build the image and run the end-to-end demo (simulate -> calibrate -> score), < 3 min
run:
	docker build -t $(IMAGE) . && docker run --rm $(IMAGE)

## serve: build and serve the API + web UI on http://localhost:$(PORT)
serve:
	docker build -t $(IMAGE) . && docker run --rm -p $(PORT):8000 $(IMAGE) serve

## test: run the full automated suite (unit, property, invariant, adversarial, integration) in a container
test:
	docker build --target test -t $(IMAGE)-test . && docker run --rm $(IMAGE)-test

## evaluate: full scenario x seed matrix (out-of-sample seeds 101-103), reports in ./reports/runs
evaluate:
	mkdir -p reports && docker build -t $(IMAGE) . && docker run --rm --user "$$(id -u):$$(id -g)" \
	  -v "$(CURDIR)/reports:/app/reports" $(IMAGE) evaluate --scenario base,sector_shock,rate_shock,fat_tails,contaminated,sparse,new_issuers,combined_stress \
	  --seed 101,102,103 --out /app/reports/runs

## bench: latency/throughput micro-benchmarks (local venv)
bench:
	PYTHONPATH=src $(PY) benchmarks/bench_engine.py

## lock: re-resolve hash-locked requirements on the target platform (linux, py3.11)
lock:
	docker run --rm -v "$(CURDIR):/w" -w /w python:3.11.9-slim-bookworm sh -c \
	  "pip install -q pip-tools==7.4.1 && \
	   pip-compile --generate-hashes --strip-extras --allow-unsafe --no-header -o requirements.lock requirements.in && \
	   pip-compile --generate-hashes --strip-extras --allow-unsafe --no-header -o requirements-dev.lock requirements-dev.in"

local-install:
	$(PY) -m venv .venv && .venv/bin/pip install --require-hashes --no-deps -r requirements-dev.lock

local-run:
	PYTHONPATH=src .venv/bin/python -m calibre.cli demo

local-test:
	PYTHONPATH=src .venv/bin/python -m pytest

local-serve:
	PYTHONPATH=src .venv/bin/python -m calibre.cli serve --port $(PORT)

clean:
	rm -rf reports/runs .pytest_cache .hypothesis
