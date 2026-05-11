# Release Checklist

Final verification, local merge, and push steps for the thesis implementation.

## Pre-release verification

Run all quality checks locally. Every command must pass with zero errors.

```bash
cd /Users/cristian/Development/Thesis/implementation

# 1. Lint
.venv/bin/python -m ruff check src tests benchmarks

# 2. Compile check
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m compileall src benchmarks

# 3. Tests
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m pytest -q

# 4. Offline evaluation (full suite — all 23 scenarios)
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m benchmarks.eval_runner

# 5. Smoke scripts
.venv/bin/python scripts/smoke_import.py
.venv/bin/python scripts/smoke_api.py
```

## PRD check

Confirm all user stories pass:

```bash
jq -e 'all(.userStories[]; .passes == true)' scripts/ralph/prd.json
```

## Repository state

Check for expected state and intentionally untracked files:

```bash
git status --short --branch
```

Expected untracked files (safe to leave out of version control):

- `uv.lock` — only if not officially adopted
- `scripts/ralph/session.log`, `scripts/ralph/caffeinate.log`, `scripts/ralph/.last-branch` — agent session artifacts
- `artifacts/` — generated evaluation outputs (gitignored)
- `data/` — ChromaDB memory storage (gitignored)

## Review changes

Inspect the full diff against the remote before pushing:

```bash
git log --oneline --decorate origin/main..main
git diff --stat origin/main..main
```

## Push

Only push after completing all checks above and reviewing the diff:

```bash
git push origin main
```

## Post-push

- Verify CI passes on GitHub Actions.
- Confirm the offline evaluation smoke step completes in CI.
- Tag a release if this is a milestone commit:

```bash
git tag -a v1.0.0 -m "Thesis implementation — final release"
git push origin v1.0.0
```

## Live benchmarks (optional, manual)

Live benchmarks are **not part of the release gate**. They are run separately by the project owner after release:

1. Configure provider keys in `.env`.
2. Start the API server.
3. Execute queries through the API.
4. Collect results for thesis evidence.

Live benchmarks are never automated and never required for CI to pass.
