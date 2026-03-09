# cutile-tilegym-env

### Overview
- **Environment ID**: `cutile-tilegym-env`
- **Short description**: Multi-turn kernel-generation environment for TileGym derived ops evaluated with PyGPUBench on Modal B200.
- **Tags**: eval, multi-turn, coding, cutile, cuda, tilegym, pygpubench

### Datasets
- **Primary dataset(s)**: Static packaged TileGym-benchmark-style dataset embedded in the environment (`src/dataset.py`).
- **Source links**: TileGym and PyGPUBench repositories used as guidance for task design.
- **Split sizes**: Determined at runtime from selected definitions; each example contains one definition plus a selected workload set optionally bucketed into small/medium/large input sizes.

### Task
- **Type**: multi-turn code generation
- **Language target**: cutile (`cuda.tile`)
- **In-context guidance**: The system prompt includes a compact cutile core reference (execution model and key APIs) plus minimal vector-add and matmul launch patterns derived from `cutile-python` docs/samples.
- **Output format expectations**: The model should return code wrapped in `<python>...</python>` or a fenced `python` block. Code extraction prefers `<python>...</python>` and falls back to fenced code.
- **Rubric overview**: Reward is based on the best submitted solution: `correctness_score * performance_score`, where `performance_score = speedup_factor / (1 + speedup_factor)`. Evaluation for one example runs across the selected workloads for that definition; `speedup_factor` is the average speedup across those workloads.

### Quickstart

Deploy the Modal runner:

```bash
modal deploy environments/cutile_tilegym_env/src/modal_runner.py
```

Run an evaluation:

```bash
prime eval run cutile-tilegym-env
```

### Environment Arguments

| Arg | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `definitions` | list[str] \| null | `null` | Optional definition-name filter. |
| `workload_limit_per_definition` | int \| null | `8` | Maximum workloads included per generated example. With input-size bucketing enabled, this limit applies per size bucket. Set `null` to use all workloads in each generated example. |
| `input_size_bucketing` | bool | `true` | Split each definition's workloads into input-size buckets (`small`,`medium`,`large`) using axis-based size scoring. |
| `num_turns` | int | `4` | Maximum multi-turn iterations per rollout. |
| `stop_on_first_pass` | bool | `false` | Stop policy for multi-turn rollouts. `false`: always use full turn budget. `true`: stop once a submission passes. |
| `iterations` | int | `16` | Number of generated test cases per PyGPUBench trial (`>2`). |
| `num_trials` | int | `2` | Number of PyGPUBench trials per workload. |
| `seed` | int | `7` | Base RNG seed for benchmark input generation. |
| `discard_l2` | bool | `true` | Whether PyGPUBench should discard cache lines before timed runs. |
| `rtol` | float | `1e-2` | Relative tolerance for correctness checks. |
| `atol` | float | `1e-2` | Absolute tolerance for correctness checks. |

### Metrics

| Metric | Meaning |
| ------ | ------- |
| `reward` | Main scalar reward (`correctness_score * performance_score`). |
| `correctness_score` | Correctness score of the best submission in the rollout. |
| `performance_score` | Normalized performance score of the best submission: `speedup_factor / (1 + speedup_factor)`. |
| `is_passed` | `1.0` when the best submission status is `PASSED`, else `0.0`. |

### Included Definitions
This environment uses definitions derived from the TileGym benchmark repository (including forward and backward-style tasks).
Source repository: [NVIDIA/TileGym](https://github.com/NVIDIA/TileGym)
