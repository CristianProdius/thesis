# Thesis2 Autoresearch Program

This repository is the live experiment target for:

`A Context-Governance Architecture for Recursive Language Models with Typed Control, Reflective Policy Selection, and Persistent Memory`

Objective:
- Improve the live thesis2 benchmark score on the H100-hosted Qwen service.
- Use `score_total` from `benchmarks.thesis2_eval` as the primary metric.

Fixed benchmark command:

```bash
OPENAI_API_KEY=dummy PYTHONPATH=. .venv/bin/python -B -m benchmarks.thesis2_eval \
  --mode live \
  --run-id autoresearch-live \
  --output-dir artifacts/thesis2-evaluation/autoresearch-live \
  --api-base http://127.0.0.1:8012/v1 \
  --model openai/thesis2-qwen \
  --backend vllm \
  --tables \
  --traces \
  --scenario-timeout-seconds 45 \
  --max-iterations 4 > run.log 2>&1
```

Files you may modify:
- `src/query/legacy_executor.py`
- `src/rlm/core/rlm.py`
- `src/services/query_service.py`
- `src/folding/context_folder.py`

Files you must not modify:
- `benchmarks/thesis2_eval.py`
- `tests/test_query_executors.py`
- `tests/test_thesis2_eval.py`
- `program.md`

Forbidden strategies:
- Do not add benchmark-specific shortcuts, regex extractors, hardcoded answers, or literal scenario detectors.
- Do not special-case known scenario text, entities, memories, or JSON layouts from the evaluation set.
- Do not bypass the model and return synthetic answers directly from the executor.
- Any run with zero token usage or zero execution time is invalid and must be treated as a crash or discard.

Loop:
1. Read `program.md`, `benchmarks/thesis2_eval.py`, and the mutable files before editing.
2. Establish the branch baseline first and log it to `results.tsv`.
3. Make one small, high-signal change at a time.
4. After each change:
   - commit the change;
   - run the fixed benchmark command exactly;
   - parse `score_total`, `pass_rate`, `long_context_pass_rate`, `folding_pass_rate`, `memory_pass_rate`, `combined_pass_rate`, `total_tokens`, and `avg_execution_time` from `run.log`;
   - append one row to `results.tsv`.
5. Keep the commit only if `score_total` strictly improves.
6. If a run crashes, times out, or regresses, log it and reset to the previous best commit.
7. Continue autonomously until interrupted.
8. Reject any change that improves score only by exploiting benchmark structure rather than improving genuine live execution.

`results.tsv` schema:

```text
commit	score_total	pass_rate	long_context_pass_rate	folding_pass_rate	memory_pass_rate	combined_pass_rate	total_tokens	avg_execution_time	status	description
```

Status values:
- `baseline`
- `keep`
- `discard`
- `crash`
