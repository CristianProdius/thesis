# Research Completion Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the thesis implementation as a research-grade, reproducible, locally verified software artifact without running paid live benchmarks.

**Architecture:** Ralph will execute small PRD stories locally. Each story must improve one bounded subsystem: evaluation, evidence, robustness, docs, CI, lint, or final release readiness. The implementation remains offline-first and uses dependency injection/fakes for all automated checks.

**Tech Stack:** Python 3.11+, FastAPI, DSPy, pytest, ruff, shell scripts, Ralph, Claude Code, tmux.

---

## File Structure

- `scripts/ralph/prd.json`: canonical Ralph story list.
- `scripts/ralph/CLAUDE.md`: autonomous-agent instructions.
- `scripts/ralph/progress.txt`: append-only Ralph progress log.
- `docs/runbooks/overnight-ralph.md`: tmux and morning-review runbook.
- `docs/evaluation/`: expected location for evaluation methodology and generated summaries.
- `benchmarks/`: deterministic and optional live benchmark code.
- `tests/`: regression and harness tests.
- `.github/workflows/ci.yml`: CI quality gates.

## Local Setup Before Starting Ralph

- [ ] **Step 1: Confirm local main contains Phase 4**

Run:

```bash
cd /Users/cristian/Development/Thesis/implementation
git status --short --branch
git log --oneline --decorate -5
```

Expected:

```text
## main
```

`main` should include the local merge commit `merge: integrate api dependency wiring`.

- [ ] **Step 2: Install dependencies**

Run:

```bash
cd /Users/cristian/Development/Thesis/implementation
python3 -m venv .venv || true
.venv/bin/pip install -e ".[dev,memory]"
```

Expected: install exits with code `0`.

- [ ] **Step 3: Run baseline verification**

Run:

```bash
cd /Users/cristian/Development/Thesis/implementation
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests benchmarks
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m compileall src benchmarks
```

Expected before Ralph: pytest passes; ruff may fail only on known pre-existing memory lint debt if not yet fixed.

## Ralph Execution

- [ ] **Step 4: Start Ralph in tmux**

Run:

```bash
cd /Users/cristian/Development/Thesis/implementation
tmux new-session -d -s thesis-ralph 'cd /Users/cristian/Development/Thesis/implementation && scripts/ralph/ralph.sh --tool claude 80'
```

Expected: tmux session `thesis-ralph` starts.

- [ ] **Step 5: Watch the run**

Run:

```bash
tmux attach -t thesis-ralph
```

Detach with `Ctrl-b d`.

- [ ] **Step 6: Check progress without attaching**

Run:

```bash
cd /Users/cristian/Development/Thesis/implementation
tail -80 scripts/ralph/progress.txt
jq '.userStories[] | {id, title, passes}' scripts/ralph/prd.json
git log --oneline -20
```

Expected: stories gradually change to `"passes": true`.

## Morning Review

- [ ] **Step 7: Stop only if needed**

Run only if the loop is stuck or has gone beyond desired runtime:

```bash
tmux send-keys -t thesis-ralph C-c
```

- [ ] **Step 8: Verify final local state**

Run:

```bash
cd /Users/cristian/Development/Thesis/implementation
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests benchmarks
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m compileall src benchmarks
git status --short --branch
jq -e 'all(.userStories[]; .passes == true)' scripts/ralph/prd.json
```

Expected:

```text
All tests pass.
All ruff checks pass.
compileall exits 0.
jq exits 0.
```

- [ ] **Step 9: Review artifacts**

Run:

```bash
cd /Users/cristian/Development/Thesis/implementation
find docs/evaluation artifacts/evaluation -maxdepth 3 -type f -print 2>/dev/null | sort
sed -n '1,220p' docs/evaluation/README.md
```

Expected: evaluation docs and deterministic artifact examples exist.

- [ ] **Step 10: Push only after manual approval**

Do not run this until the final local state has been reviewed:

```bash
cd /Users/cristian/Development/Thesis/implementation
git push origin main
```

