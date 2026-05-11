.PHONY: help setup test test-verbose lint compile eval-offline sample-evidence \
       report verify-research api bench-all paper-short paper-long thesis clean

VENV := .venv/bin
PYTHON := $(VENV)/python
PYCACHE_ENV := PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache

help:
	@echo "Available targets:"
	@echo ""
	@echo "Research workflow:"
	@echo "  make setup            - Install dependencies via uv"
	@echo "  make test             - Run tests (quiet)"
	@echo "  make test-verbose     - Run tests (verbose)"
	@echo "  make lint             - Run ruff linter"
	@echo "  make compile          - Byte-compile all Python sources"
	@echo "  make eval-offline     - Run offline evaluation runner"
	@echo "  make sample-evidence  - Generate sample research evidence artifacts"
	@echo "  make report           - Generate thesis-ready research report"
	@echo "  make verify-research  - Run full offline verification (test+lint+compile+eval+evidence+report)"
	@echo ""
	@echo "Application:"
	@echo "  make api              - Run main FastAPI service (reload, :8000)"
	@echo "  make bench-all        - Run all benchmarks"
	@echo ""
	@echo "Documents:"
	@echo "  make paper-short      - Build short conference paper PDF"
	@echo "  make paper-long       - Build long paper PDF"
	@echo "  make thesis           - Build thesis PDF"
	@echo ""
	@echo "  make clean            - Remove build artifacts and caches"

# --- Research workflow targets ---

setup:
	uv sync --all-extras

test:
	$(PYCACHE_ENV) $(PYTHON) -m pytest -q

test-verbose:
	$(PYCACHE_ENV) $(PYTHON) -m pytest -vv

lint:
	$(PYTHON) -m ruff check src tests benchmarks tools scripts

compile:
	$(PYCACHE_ENV) $(PYTHON) -m compileall src benchmarks tools scripts

eval-offline:
	$(PYTHON) -m benchmarks.eval_runner --mode offline

sample-evidence:
	$(PYTHON) scripts/generate_sample_evidence.py

report: sample-evidence
	$(PYTHON) scripts/generate_research_report.py

verify-research: test lint compile eval-offline sample-evidence report
	@echo ""
	@echo "=== All offline verification checks passed ==="

# --- Application targets ---

api:
	uv run uvicorn src.main:app --reload --port 8000

bench-all:
	uv run python benchmarks/run_benchmarks.py --test all

# --- Document targets ---

paper-short:
	cd paper && xelatex -interaction=nonstopmode -halt-on-error conf-smd-utm-2026-short.tex

paper-long:
	cd paper && xelatex -interaction=nonstopmode -halt-on-error god-rlm-paper-long.tex
	cd paper && xelatex -interaction=nonstopmode -halt-on-error god-rlm-paper-long.tex

thesis:
	cd thesis && xelatex -interaction=nonstopmode -halt-on-error thesis.tex
	cd thesis && bibtex thesis
	cd thesis && xelatex -interaction=nonstopmode -halt-on-error thesis.tex
	cd thesis && xelatex -interaction=nonstopmode -halt-on-error thesis.tex

clean:
	bash scripts/cleanup.sh
