from __future__ import annotations

from dataclasses import dataclass

_MODAL_GPUS = {"B200"}
DEFAULT_DATASET_REPO = "flashinfer-ai/flashinfer-trace"
DEFAULT_DATASET_CACHE_DIR = "~/.cache/flashinfer_bench_env/datasets/flashinfer-trace"
FIXED_GPU = "B200"
FIXED_LANGUAGE = "triton"
FIXED_MODAL_APP_NAME = "flashinfer-bench-env-runner"
FIXED_MODAL_FUNCTION_PREFIX = "eval_flashinfer"

if FIXED_GPU not in _MODAL_GPUS:
    raise ValueError(f"Unsupported fixed GPU '{FIXED_GPU}'. Expected one of: {sorted(_MODAL_GPUS)}")


@dataclass
class FlashInferBenchConfig:
    dataset_repo: str = DEFAULT_DATASET_REPO
    dataset_cache_dir: str = DEFAULT_DATASET_CACHE_DIR
    definitions: list[str] | None = None
    workload_limit_per_definition: int | None = 8
    input_size_bucketing: bool = True
    num_turns: int = 4
    stop_on_first_pass: bool = False
    warmup_runs: int = 1
    iterations: int = 50
    num_trials: int = 2
    rtol: float = 1e-2
    atol: float = 1e-2
    timeout_s: int = 120

    def __post_init__(self) -> None:
        if not self.dataset_repo:
            raise ValueError("dataset_repo is required")

        if self.num_turns <= 0:
            raise ValueError("num_turns must be > 0")

        if not isinstance(self.stop_on_first_pass, bool):
            raise ValueError("stop_on_first_pass must be a bool")

        if (
            self.workload_limit_per_definition is not None
            and self.workload_limit_per_definition <= 0
        ):
            raise ValueError("workload_limit_per_definition must be > 0 when provided")
        if not isinstance(self.input_size_bucketing, bool):
            raise ValueError("input_size_bucketing must be a bool")

        if self.warmup_runs < 0 or self.iterations <= 0 or self.num_trials <= 0:
            raise ValueError("warmup_runs/iterations/num_trials must be positive")

        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
