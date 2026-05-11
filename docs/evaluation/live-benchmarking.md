# Live Benchmarking

Live benchmarking allows evaluation against real model providers (OpenAI, Anthropic, OpenRouter, vLLM) for final thesis evidence collection. It is protected by multiple safety gates to prevent accidental cost incursion.

## Safety Design

Live mode is **never executed by automated pipelines**. The following safety gates are enforced:

1. **Explicit opt-in** — `--allow-live` flag is required; omitting it rejects the run.
2. **Budget cap** — `--max-budget-usd` must be a positive finite number.
3. **Provider config** — both `--provider` and `--model` must be specified.
4. **Automation block** — even with all gates satisfied, the CLI exits with code 1 to prevent automated live execution. Manual execution requires custom scripts that use the validated `LiveRunConfig` directly.

## CLI Usage

```bash
# This intentionally fails — safety gates not satisfied
.venv/bin/python -m benchmarks.eval_runner --mode live

# This validates config but still blocks automated execution
.venv/bin/python -m benchmarks.eval_runner --mode live \
  --allow-live \
  --max-budget-usd 5.00 \
  --provider openai \
  --model gpt-4o
```

The CLI validates the configuration and prints a clear error message explaining that automated live execution is blocked.

## Components

### ProviderConfig

Immutable configuration for a live model provider:

| Field | Type | Description |
|-------|------|-------------|
| `provider` | str | Provider name (e.g., `openai`, `anthropic`, `openrouter`) |
| `model` | str | Model identifier (e.g., `gpt-4o`, `claude-sonnet-4-20250514`) |
| `api_base` | str | Optional custom API endpoint for vLLM or self-hosted providers |

### BudgetTracker

Local budget accounting (no billing API contact):

| Field | Type | Description |
|-------|------|-------------|
| `max_budget_usd` | float | Hard budget cap in USD |
| `spent_usd` | float | Accumulated spend |
| `calls` | int | Number of provider calls recorded |

Rejects zero, negative, infinity, and NaN budgets at construction time.

### LiveRunConfig

Validated, immutable configuration object that downstream code can inspect:

| Field | Type | Description |
|-------|------|-------------|
| `allow_live` | bool | Must be True |
| `provider_config` | ProviderConfig | Validated provider/model config |
| `budget` | BudgetTracker | Budget accounting |
| `dry_run` | bool | If True, validate but do not call providers |
| `tags` | list[str] | Optional run metadata tags |

### validate_live_cli_args()

Single validation entry point used by the eval_runner CLI. Returns a `LiveRunConfig` on success or raises `LiveRunnerError` with a human-readable message.

## CI Safety

The CI quality gates in `prd.json` and `.github/workflows/ci.yml` never include `--allow-live`. All automated evaluation uses `--mode offline` exclusively.

## Manual Live Execution (for thesis owner)

To run live benchmarks for final evidence collection:

1. Set environment variables for provider credentials (see `.env.example`).
2. Write a custom script that calls `validate_live_cli_args()` to obtain a `LiveRunConfig`.
3. Use the validated config to execute scenarios through the real `QueryService` with live providers.
4. Record spend via `BudgetTracker.record_spend()` after each call.
5. Write artifacts using `write_artifacts()` for thesis inclusion.
