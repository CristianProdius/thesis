# Ablation Study

The ablation study runner isolates the contributions of the two main subsystems — **context folding** and **persistent memory** — by executing the same scenario set under four controlled configurations.

## Research Motivation

Ablation studies are standard practice in ML research for demonstrating that each proposed component contributes positively to the overall system. Without ablation evidence, it is impossible to distinguish a system improvement from a lucky interaction between subsystems.

## Configurations

| Config Name | Folding | Memory | Purpose |
|-------------|---------|--------|---------|
| `baseline_dspy` | Off | Off | DSPy-only baseline; no augmentation |
| `folding_only` | On | Off | Isolates folding contribution |
| `memory_only` | Off | On | Isolates memory contribution |
| `folding_memory` | On | On | Full system; both subsystems active |

Each configuration is defined as an immutable `AblationConfig` in `benchmarks/ablations.py`.

## Running an Ablation Study

```bash
# All standard scenarios under all four configs (offline)
.venv/bin/python -m benchmarks.eval_runner --ablation

# Filter to specific categories
.venv/bin/python -m benchmarks.eval_runner --ablation --category baseline long_context

# Custom output directory
.venv/bin/python -m benchmarks.eval_runner --ablation --output-dir ./ablation-run
```

The `--ablation` flag skips robustness scenarios (they use their own service instances) and runs only standard `ScenarioInput` objects through the four configs.

## How It Works

1. `collect_inputs()` gathers the standard scenario set.
2. `AblationRunner.run()` iterates over each config and each input.
3. For each (config, input) pair, the input is cloned via `copy.copy()` and its `fold_enabled` / `memory_enabled` flags are set to match the config.
4. The adapted input is executed by `ScenarioRunner.run()`.
5. The resulting `EvalResult` is tagged with the `AblationConfig`.

## Aggregate Metrics

After execution, `compute_aggregates()` groups results by config and computes:

| Metric | Description |
|--------|-------------|
| Pass rate | Fraction of scenarios that passed |
| Avg execution time | Mean wall-clock time per scenario |
| Total tokens | Sum of all model token usage |
| Avg folding ratio | Mean compression ratio (1.0 = no compression) |
| Total memory retrievals | Count of memory retrievals across all scenarios |

## Delta Analysis

`compute_deltas()` computes the difference between each config and the `baseline_dspy` reference:

- **Pass rate delta** — percentage-point change (e.g., +5.0pp)
- **Execution time delta** — seconds faster/slower
- **Token delta** — total token difference
- **Folding ratio delta** — compression improvement
- **Memory retrievals delta** — additional retrievals from memory

## Artifacts

Ablation results appear in the standard artifact files:

- **`results.json`** / **`results.jsonl`** — each result record includes an `ablation` field with the config used.
- **`summary.md`** — includes an "Ablation Study" section with aggregate and delta tables when ablation results are present.

## Thesis Usage

1. Run the ablation suite to produce a timestamped artifact set.
2. Reference the aggregate and delta tables in the thesis results chapter.
3. Use the delta analysis to argue that each subsystem provides measurable improvement over the baseline.
4. Cite the `metadata.json` for environment reproducibility.
