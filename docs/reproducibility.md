# Reproducibility Guide

This document explains how to reproduce all research artifacts from a clean clone
without any paid provider credentials.

## Prerequisites

- **Python 3.11+** (3.12 recommended)
- **uv** package manager (`pip install uv`)
- **Docker** (optional, for containerised verification)

## Quick Start (Local)

```bash
# 1. Clone and enter the repository
git clone <repo-url> && cd implementation

# 2. Install all dependencies
make setup

# 3. Run full offline verification
make verify-research
```

`make verify-research` runs the following targets in order:

| Target           | What it does                                        |
| ---------------- | --------------------------------------------------- |
| `test`           | Pytest suite (deterministic fakes, no live calls)   |
| `lint`           | Ruff linter on `src/ tests/ benchmarks/ tools/ scripts/` |
| `compile`        | Byte-compile all Python sources                     |
| `eval-offline`   | Offline evaluation runner (all scenario categories) |
| `sample-evidence`| Generate sample research evidence artifacts         |

## Quick Start (Docker)

```bash
# Build the research image (no credentials needed)
docker build -t god-rlm-research .

# Run full verification
docker run --rm god-rlm-research

# Or run individual targets
docker run --rm god-rlm-research make test
docker run --rm god-rlm-research make eval-offline
```

## Dev Container

Open the repository in VS Code or any Dev Containers-compatible editor.
The `.devcontainer/devcontainer.json` configuration will:

1. Build the Docker image.
2. Run `make setup` after creation.
3. Set empty provider API keys to prevent accidental live calls.

## Environment Variables

| Variable              | Required? | Purpose                              |
| --------------------- | --------- | ------------------------------------ |
| `OPENAI_API_KEY`      | No        | Empty/unset for offline mode         |
| `ANTHROPIC_API_KEY`   | No        | Empty/unset for offline mode         |
| `OPENROUTER_API_KEY`  | No        | Empty/unset for offline mode         |
| `PYTHONPYCACHEPREFIX` | No        | Redirect bytecode cache (optional)   |

**No provider credentials are required for any offline command.** The Dockerfile
and devcontainer explicitly set these to empty strings.

## Individual Make Targets

```bash
make setup            # Install dependencies via uv
make test             # Run pytest (quiet)
make test-verbose     # Run pytest (verbose)
make lint             # Run ruff linter
make compile          # Byte-compile sources
make eval-offline     # Offline evaluation runner
make sample-evidence  # Generate sample evidence artifacts
make verify-research  # Full offline verification pipeline
```

## Expected Offline Results

- **Tests**: All pass with deterministic fakes and no network calls.
- **Lint**: Zero violations under project ruff configuration.
- **Compile**: All `.py` files in `src/`, `benchmarks/`, `tools/`, `scripts/` compile.
- **Eval-offline**: Produces `artifacts/evaluation/` with JSON/JSONL results, all
  generated from deterministic scenario runners and fake models.
- **Sample-evidence**: Produces `artifacts/evaluation/sample-research-evidence/` with
  full-offline evaluation, ablation study, and review packet artifacts.

## Artifact Layout

```
artifacts/
  evaluation/
    sample-research-evidence/
      full-offline/          # Full offline evaluation results
      ablation/              # Ablation study results
      review-packet.json     # Sample reviewer packet
```

All artifacts are deterministic: running the same commands from a clean clone
produces byte-identical outputs (modulo timestamps in run metadata).
