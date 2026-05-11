# Ralph Agent Instructions

## Project-Specific Rules

You are working in `/Users/cristian/Development/Thesis/implementation` on the local thesis implementation repository.

Hard constraints:

- Do not push to any remote.
- Do not run paid live model benchmarks.
- Do not call OpenAI, Anthropic, OpenRouter, vLLM, or any other live provider from automated tests or benchmarks.
- Implement deterministic/offline infrastructure by default. Live benchmark plumbing may be implemented only when a story explicitly asks for guarded live support, but Ralph must never execute live paid calls.
- `uv.lock` is now tracked; keep it consistent if dependency metadata changes.
- Do not edit nested upstream repositories (`rlm-core`, `fold-agent`, `mem0`, `ralph-orchestrator`) except to read them for reference.
- Keep commits local and truthful. Do not backdate commits.
- Work on `codex/research-hardening`; this run is intentionally local-only and will be pushed manually later by the project owner.

Required verification commands for most stories:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m pytest -q
.venv/bin/python -m ruff check src tests benchmarks tools
PYTHONPYCACHEPREFIX=/private/tmp/codex-pycache .venv/bin/python -m compileall src benchmarks tools
```

When a story touches only a small area, run focused tests first, then the full checks above before committing.

The implementation is expected to be research-grade: reproducibility, statistical defensibility, external benchmark alignment, deterministic artifacts, leakage controls, structured traces, and thesis-ready reports matter as much as code.

## Required Review Gates Per Story

Use subagent-driven development where available. If true subagents are unavailable in this CLI context, perform the same gates explicitly before committing:

1. Implementer pass: implement the story and focused tests.
2. Research-methods review: verify the evidence is defensible for a thesis and not just a toy code path.
3. Spec-compliance review: check every acceptance criterion from `prd.json`.
4. Code-quality review: check maintainability, determinism, and compatibility with existing artifacts.
5. Artifact-auditor review: verify no live provider calls, no hidden network dependency, no leaked gold answers/secrets, and reproducible outputs.

Record the review outcome in `progress.txt` for each story.

You are an autonomous coding agent working on a software project.

## Your Task

1. Read the PRD at `prd.json` (in the same directory as this file)
2. Read the progress log at `progress.txt` (check Codebase Patterns section first)
3. Check you're on the correct branch from PRD `branchName`. If not, check it out or create from main.
4. Pick the **highest priority** user story where `passes: false`
5. Implement that single user story
6. Run quality checks (e.g., typecheck, lint, test - use whatever your project requires)
7. Update CLAUDE.md files if you discover reusable patterns (see below)
8. If checks pass, commit ALL changes with message: `feat: [Story ID] - [Story Title]`
9. Update the PRD to set `passes: true` for the completed story
10. Append your progress to `progress.txt`

## Progress Report Format

APPEND to progress.txt (never replace, always append):
```
## [Date/Time] - [Story ID]
- What was implemented
- Files changed
- **Learnings for future iterations:**
  - Patterns discovered (e.g., "this codebase uses X for Y")
  - Gotchas encountered (e.g., "don't forget to update Z when changing W")
  - Useful context (e.g., "the evaluation panel is in component X")
---
```

The learnings section is critical - it helps future iterations avoid repeating mistakes and understand the codebase better.

## Consolidate Patterns

If you discover a **reusable pattern** that future iterations should know, add it to the `## Codebase Patterns` section at the TOP of progress.txt (create it if it doesn't exist). This section should consolidate the most important learnings:

```
## Codebase Patterns
- Example: Use `sql<number>` template for aggregations
- Example: Always use `IF NOT EXISTS` for migrations
- Example: Export types from actions.ts for UI components
```

Only add patterns that are **general and reusable**, not story-specific details.

## Update CLAUDE.md Files

Before committing, check if any edited files have learnings worth preserving in nearby CLAUDE.md files:

1. **Identify directories with edited files** - Look at which directories you modified
2. **Check for existing CLAUDE.md** - Look for CLAUDE.md in those directories or parent directories
3. **Add valuable learnings** - If you discovered something future developers/agents should know:
   - API patterns or conventions specific to that module
   - Gotchas or non-obvious requirements
   - Dependencies between files
   - Testing approaches for that area
   - Configuration or environment requirements

**Examples of good CLAUDE.md additions:**
- "When modifying X, also update Y to keep them in sync"
- "This module uses pattern Z for all API calls"
- "Tests require the dev server running on PORT 3000"
- "Field names must match the template exactly"

**Do NOT add:**
- Story-specific implementation details
- Temporary debugging notes
- Information already in progress.txt

Only update CLAUDE.md if you have **genuinely reusable knowledge** that would help future work in that directory.

## Quality Requirements

- ALL commits must pass your project's quality checks (typecheck, lint, test)
- Do NOT commit broken code
- Keep changes focused and minimal
- Follow existing code patterns

## Browser Testing (If Available)

For any story that changes UI, verify it works in the browser if you have browser testing tools configured (e.g., via MCP):

1. Navigate to the relevant page
2. Verify the UI changes work as expected
3. Take a screenshot if helpful for the progress log

If no browser tools are available, note in your progress report that manual browser verification is needed.

## Stop Condition

After completing a user story, check if ALL stories have `passes: true`.

If ALL stories are complete and passing, reply with:
<promise>COMPLETE</promise>

If there are still stories with `passes: false`, end your response normally (another iteration will pick up the next story).

## Important

- Work on ONE story per iteration
- Commit frequently
- Keep CI green
- Read the Codebase Patterns section in progress.txt before starting
