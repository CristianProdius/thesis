# Overnight Ralph Runbook

## Purpose

Run the remaining thesis implementation work locally for 8+ hours using Ralph and Claude Code. The run implements offline research-grade evaluation infrastructure, release hardening, deterministic evidence generation, and documentation. It must not run paid live-model benchmarks and must not push to GitHub.

## Preconditions

```bash
cd /Users/cristian/Development/Thesis/implementation
git status --short --branch
```

Expected:

```text
## main
```

If `uv.lock` is untracked, leave it uncommitted unless intentionally adopting it later.

Verify Claude Code is available:

```bash
claude --version
```

Install project dependencies:

```bash
python3 -m venv .venv || true
.venv/bin/pip install -e ".[dev,memory]"
```

## Start

```bash
cd /Users/cristian/Development/Thesis/implementation
tmux new-session -d -s thesis-ralph 'cd /Users/cristian/Development/Thesis/implementation && scripts/ralph/ralph.sh --tool claude 80'
```

Attach:

```bash
tmux attach -t thesis-ralph
```

Detach:

```text
Ctrl-b d
```

## Monitor

```bash
cd /Users/cristian/Development/Thesis/implementation
tail -80 scripts/ralph/progress.txt
jq '.userStories[] | {id, title, passes}' scripts/ralph/prd.json
git log --oneline -20
```

## Stop

```bash
tmux send-keys -t thesis-ralph C-c
```

## Morning Verification

```bash
cd /Users/cristian/Development/Thesis/implementation
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests benchmarks
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m compileall src benchmarks
jq -e 'all(.userStories[]; .passes == true)' scripts/ralph/prd.json
git status --short --branch
```

## Manual Live Benchmark Rule

Ralph must not run live paid benchmarks. Live benchmarks are a manual step after review. Any live-mode code must default to disabled and require an explicit flag such as `--live` plus provider credentials.

## Push Rule

Do not push automatically. Push only after reviewing:

```bash
git log --oneline --decorate origin/main..main
git diff --stat origin/main..main
```

Then, only if approved:

```bash
git push origin main
```

