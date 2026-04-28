# Thesis Implementation

Canonical implementation repository for the thesis system described as the God RLM Endpoint.

The implementation surface in this repository is:

- `src/api`: FastAPI entrypoints and schemas;
- `src/folding`: context folding policy and summarization helpers;
- `src/memory`: persistent memory storage, extraction, and retrieval;
- `src/rlm`: legacy in-tree RLM code kept for migration compatibility;
- `tests`: API and subsystem tests;
- `benchmarks`: evaluation harness for thesis evidence.

## Current direction

The active architecture target is a DSPy-first query engine that preserves the existing API contract while separating:

- query execution;
- context folding;
- persistent memory;
- application wiring and evaluation.

## Local setup

1. Create a virtual environment:

```bash
python3 -m venv .venv
```

2. Install the project with development and memory extras:

```bash
.venv/bin/pip install -e ".[dev,memory]"
```

3. Run tests:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/pytest -q
```

4. Run the API locally:

```bash
.venv/bin/python -m uvicorn src.main:app --reload --port 8000
```

## Git workflow

- `main` is the stable integration branch;
- subsystem work lands on named feature branches such as `infra/repo-bootstrap` or `feat/dspy-rlm-core`;
- work is reviewed through pull requests into `main`.
