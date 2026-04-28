.PHONY: help api test test-verbose bench-all paper-short paper-long thesis clean

help:
	@echo "Available targets:"
	@echo "  make api          - Run main FastAPI service (reload, :8000)"
	@echo "  make test         - Run tests (quiet)"
	@echo "  make test-verbose - Run tests (verbose)"
	@echo "  make bench-all    - Run all benchmarks"
	@echo "  make paper-short  - Build short conference paper PDF"
	@echo "  make paper-long   - Build long paper PDF"
	@echo "  make thesis       - Build thesis PDF"
	@echo "  make clean        - Remove build artifacts and caches"

api:
	uv run uvicorn src.main:app --reload --port 8000

test:
	uv run pytest -q

test-verbose:
	uv run pytest -vv

bench-all:
	uv run python benchmarks/run_benchmarks.py --test all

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
