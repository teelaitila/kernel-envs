# backend-bench

### Overview
- **Environment ID**: `backend-bench`
- **Short description**: Environment to evaluate LLMs on the ability to generate correct and fast GPU kernels, passing tests provided by `Torch`
- **Tags**: eval, multi-turn, reasoning, coding, code, cuda, triton

### Datasets
- **Primary dataset(s)**: `BackendBench` - evaluation suite for testing how well LLMs and humans can write PyTorch backends
- **Source links**: https://github.com/meta-pytorch/BackendBench

### Task
- **Type**: multi-turn
- **Parser**: custom - expects the final submission inside `<answer>...</answer>` tags; if the answer contains a fenced Python block, that block is extracted as the submitted code
- **Rubric overview**: The rubric includes reward functions for correctness and efficiency. The reward being `correctness_score * performance_score`, which are provided by the `BackendBench`.

### Quickstart
Deploy the Modal runner from this environment directory:

```bash
modal deploy src/modal_runner.py
```

Run an evaluation with default settings:

```bash
prime eval run backend-bench --skip-upload -m <model>
```

Configure environment-specific arguments:

```bash
prime eval run backend-bench --skip-upload -m Qwen/Qwen3-32B -a '{"gpu":"H100","suite":"torchbench","num_turns":10,"feedback_loop":"until_max_turns"}'
```

#### Important notes:
- Make sure to have [Modal](https://modal.com/) set up and credits available. Dataset construction and kernel evaluation both run remotely on Modal.
- The selected `gpu` determines both which Modal GPU builds the dataset and which Modal GPU runs the benchmark.
- Feedback loops can become long. For 3+ turns, models with large context windows are recommended.
- `facto` support is provided by the Modal GPU image; it does not need to be installed on the local host.
- The model must return its final code inside `<answer>...</answer>` tags.


### Environment Argument
Document any supported environment arguments and their meaning. Example:

| Arg | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `suite` | str | `"torchbench"` | Controls which suite of tasks the model is evaluated on. Options are `smoke`, `opinfo`, `torchbench` and `facto` |
| `ops` | list[str] | `[]` | List of specific ops to evaluate. If empty, evaluates all ops in the selected suite. See [Torch IR](https://docs.pytorch.org/docs/main/torch.compiler_ir.html) for details |
| `gpu` | str | `"H100"` | Which Modal GPU to use. Options are `T4`, `L4`, `A100`, `H100`, `H200` and `B200`. This controls both dataset construction and evaluation. |
| `num_turns` | int | `1` | Number of turns in the feedback loop. If >1, the model gets feedback on correctness and performance of its previous attempt and can try to improve it. |
| `feedback_loop` | str | `"until_max_turns"` | How to handle the feedback loop. Options are `until_max_turns` (model gets `num_turns` attempts), `until_correct` (model gets up to `num_turns` attempts but stops if it gets it correct) and `none` (model only gets one attempt, no feedback). |

### Metrics
Summarize key metrics your rubric emits and how they’re interpreted.

| Metric | Meaning |
| ------ | ------- |
| `reward` | Main reward metric - calculated as `performance_score * correctness_score`. Best performing kernel is selected in case of multiple turns. |
| `last_reward` | Reward (calculated as above) of the last turn. |
| `best_reward` | Best reward across all turns. |
| `test_accuracy` | Fraction of tests passed by the best performing kernel. |
| `perf_accuracy` | Fraction of performance tests passed by the best performing kernel. |
| `best_run_performance_score` | Performance score of the best performing kernel. |
| `best_run_correctness_score` | Correctness score of the best performing kernel. |

### TODO

- [ ] Better/configurable system prompt
- [ ] Possibly save kernels to a directory
- [ ] Add evaluations
