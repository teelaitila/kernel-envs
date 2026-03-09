# flashinfer-bench-env

### Overview
- **Environment ID**: `flashinfer-bench-env`
- **Short description**: Multi-turn environment that ports FlashInfer-Bench kernel submission/evaluation to verifiers with Modal-backed B200 execution.
- **Tags**: eval, multi-turn, coding, triton, cuda, flashinfer

### Datasets
- **Primary dataset(s)**: FlashInfer Trace (Definition + selected workload sets per definition).
- **Source links**: https://huggingface.co/datasets/flashinfer-ai/flashinfer-trace
- **Split sizes**: Determined at runtime from selected definitions; each example contains one definition plus a selected workload set optionally bucketed into small/medium/large input sizes.

### Task
- **Type**: multi-turn code generation
- **Output format expectations**: The model should return code wrapped in `<python>...</python>` or a fenced `python` block. The environment extracts code then evaluates it as `main.py::run`.
- **Rubric overview**: Reward is based on the best submitted solution: `correctness_score * performance_score`, where `performance_score = speedup_factor / (1 + speedup_factor)`. Evaluation for one example runs across the selected workloads for that definition; `speedup_factor` is the average speedup across those workloads.

### Quickstart

Note:
- Modal must be configured on the machine running evaluation, with enough credits for B200 jobs.
- On larger reasoning models, rollouts can take 30+ minutes with default settings.

```bash
modal deploy environments/flashinfer_bench_env/src/modal_runner.py
```

Run an evaluation:

```bash
prime eval run flashinfer-bench-env
```

### Environment Arguments

| Arg | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `definitions` | list[str] \| null | `null` | Optional definition-name filter. |
| `workload_limit_per_definition` | int \| null | `8` | Maximum workloads included per generated example. With input-size bucketing enabled, this limit applies per size bucket. Set `null` to use all workloads in each generated example. |
| `input_size_bucketing` | bool | `true` | Split each definition's workloads into input-size buckets (`small`,`medium`,`large`) using axis-based size scoring. |
| `num_turns` | int | `4` | Maximum multi-turn tool iterations per rollout. |
| `stop_on_first_pass` | bool | `false` | Stop policy for multi-turn rollouts. `false`: always use full turn budget. `true`: stop once a submission passes. |
| `warmup_runs` | int | `1` | Warmup runs for benchmark config passed to evaluator. |
| `iterations` | int | `50` | Iterations per trial. |
| `num_trials` | int | `2` | Number of benchmark trials. |
| `rtol` | float | `1e-2` | Relative tolerance for correctness check. |
| `atol` | float | `1e-2` | Absolute tolerance for correctness check. |
| `timeout_s` | int | `120` | Timeout for benchmark execution. |


### Metrics

| Metric | Meaning |
| ------ | ------- |
| `reward` | Main scalar reward (`correctness_score * performance_score`). |
| `correctness_score` | Correctness score of the best submission in the rollout. |
| `performance_score` | Normalized performance score of the best submission: `speedup_factor / (1 + speedup_factor)`. |
| `is_passed` | `1.0` when the best submission status is `PASSED`, else `0.0`. |
