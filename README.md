# God RLM Endpoint — Thesis Implementation

Canonical implementation repository for the thesis system: a DSPy-first query engine with context folding and persistent memory.

## Architecture overview

```
┌─────────────────────────────────────────────────────┐
│                    FastAPI (src/api)                 │
│         /api/v1/query · /api/health · /api/memory   │
└────────────┬──────────────┬──────────────┬──────────┘
             │              │              │
    ┌────────▼──────┐ ┌────▼─────┐ ┌──────▼──────┐
    │ QueryService  │ │ Folding  │ │   Memory    │
    │ (src/services)│ │(src/fold)│ │ (src/memory)│
    └────────┬──────┘ └──────────┘ └─────────────┘
             │
    ┌────────▼──────────────────┐
    │  DSPy Executor / Legacy   │
    │  (src/query · src/rlm)    │
    └───────────────────────────┘
```

The `QueryService` orchestrates every request:

1. **Memory retrieval** — if enabled, relevant memories are fetched and merged into context.
2. **Query execution** — the DSPy-first executor (or legacy RLM fallback) processes the query.
3. **Context folding** — if enabled and token usage exceeds the threshold, context is summarized.
4. **Memory storage** — post-response facts are extracted and stored for future sessions.

### Source layout

| Directory | Purpose |
|-----------|---------|
| `src/api` | FastAPI routes, schemas, dependency injection |
| `src/query` | DSPy executor, legacy RLM executor, routing executor |
| `src/folding` | Context folding policy, summarization prompts, utilities |
| `src/memory` | Persistent memory store, extractor, retriever (ChromaDB) |
| `src/services` | QueryService, FoldingService, MemoryService orchestration |
| `src/rlm` | Legacy in-tree RLM code for migration compatibility |
| `src/config.py` | Pydantic-settings configuration from environment variables |
| `tests/` | API and subsystem tests |
| `benchmarks/` | Evaluation harness — scenarios, fakes, runner, data models |
| `scripts/` | Smoke tests and utility scripts |
| `docs/` | Evaluation methodology, research mapping, runbooks |

## Setup

### Prerequisites

- Python 3.11+
- `pip` (included with Python)

### Fresh clone setup

```bash
git clone <repo-url>
cd implementation

# Create virtual environment
python3 -m venv .venv

# Install with development and memory extras
.venv/bin/pip install -e ".[dev,memory]"

# Copy environment template
cp .env.example .env
# Edit .env with your provider keys (optional — not needed for offline work)
```

### Configuration

All configuration is via environment variables (or `.env` file). See `.env.example` for the full list. Key groups:

| Variable | Default | Purpose |
|----------|---------|---------|
| `OPENAI_API_KEY` | — | OpenAI provider key (live mode only) |
| `ANTHROPIC_API_KEY` | — | Anthropic provider key (live mode only) |
| `DEFAULT_MODEL` | `gpt-4o` | Default model for query execution |
| `FOLD_ENABLED` | `true` | Enable context folding |
| `FOLD_MAX_TOKENS` | `128000` | Max token window before folding triggers |
| `FOLD_THRESHOLD` | `0.95` | Usage ratio that triggers folding |
| `MEMORY_STORAGE_PATH` | `./data/memory` | ChromaDB storage directory for persistent memory |
| `VLLM_BASE_URL` | — | OpenAI-compatible vLLM endpoint (optional) |

### Running the API

```bash
# Start the server (requires provider keys in .env for live queries)
.venv/bin/python -m uvicorn src.main:app --reload --port 8000

# API docs at http://localhost:8000/docs
# Health check at http://localhost:8000/api/health
```

## Verification commands

These commands match what CI runs. All must pass before committing:

```bash
# Lint
.venv/bin/python -m ruff check src tests benchmarks

# Compile check (catches syntax errors without executing)
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m compileall src benchmarks

# Tests
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m pytest -q

# Offline evaluation smoke (runs a small scenario subset)
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m benchmarks.eval_runner --mode offline --category baseline
```

No provider credentials are required for any of these commands.

## Offline evaluation

The evaluation suite uses deterministic fakes to exercise the full `QueryService` pipeline without calling external providers. No API keys, network access, or paid credits are needed.

```bash
# Run all 23 offline scenarios
.venv/bin/python -m benchmarks.eval_runner

# Filter by category
.venv/bin/python -m benchmarks.eval_runner --category baseline folding memory

# Filter by scenario ID
.venv/bin/python -m benchmarks.eval_runner --scenario baseline-simple-qa folding-above-threshold
```

Artifacts are written to `artifacts/evaluation/<run-id>/` containing `results.json`, `results.jsonl`, `metadata.json`, and `summary.md`. See `docs/evaluation/README.md` for full methodology.

### Smoke scripts

```bash
# Verify all modules import cleanly
.venv/bin/python scripts/smoke_import.py

# Verify API boots and responds without providers
.venv/bin/python scripts/smoke_api.py
```

## Live benchmarks (manual only)

Live evaluation requires real provider credentials and is **never executed by automated pipelines or CI**. The CLI intentionally rejects `--mode live`.

To run live benchmarks manually:

1. Configure provider keys in `.env` (see `.env.example`).
2. Start the API server: `.venv/bin/python -m uvicorn src.main:app --port 8000`.
3. Execute queries through the API or custom scripts against the running server.

Live benchmarks are reserved for final thesis evidence collection by the project owner. All automated evaluation uses offline mode exclusively.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` on import | Run `.venv/bin/pip install -e ".[dev,memory]"` to install all extras |
| ChromaDB/sqlite3 errors | Ensure Python 3.11+ (ships with compatible sqlite3); check `MEMORY_STORAGE_PATH` is writable |
| `ruff check` failures | Run `.venv/bin/python -m ruff check --fix src tests benchmarks` for auto-fixable issues |
| Tests fail with provider errors | Ensure no `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` env vars leak into test runs; tests must be offline |
| Offline eval produces 0 scenarios | Check `--category` / `--scenario` filters; valid categories: `baseline`, `long_context`, `folding`, `memory`, `combined`, `robustness` |
| `--mode live` rejected | This is intentional. Live benchmarks are manual. See the section above |
| Port 8000 already in use | Use `--port <other>` with uvicorn, or stop the existing process |

## Git workflow

- `main` is the stable integration branch.
- Subsystem work lands on named feature branches (e.g., `infra/repo-bootstrap`, `feat/dspy-rlm-core`).
- Work is reviewed through pull requests into `main`.
