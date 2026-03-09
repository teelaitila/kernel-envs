from __future__ import annotations

from dataclasses import dataclass

_MODAL_GPUS = {"B200"}
FIXED_GPU = "B200"
FIXED_LANGUAGE = "cutile"
FIXED_MODAL_APP_NAME = "cutile-tilegym-env-runner"
FIXED_MODAL_FUNCTION_PREFIX = "eval_cutile_tilegym"

if FIXED_GPU not in _MODAL_GPUS:
    raise ValueError(f"Unsupported fixed GPU '{FIXED_GPU}'. Expected one of: {sorted(_MODAL_GPUS)}")


@dataclass
class TileGymPyGpuBenchConfig:
    definitions: list[str] | None = None
    workload_limit_per_definition: int | None = 8
    input_size_bucketing: bool = True
    num_turns: int = 4
    stop_on_first_pass: bool = False

    iterations: int = 16
    num_trials: int = 2
    seed: int = 7
    discard_l2: bool = True

    rtol: float = 1e-2
    atol: float = 1e-2

    def __post_init__(self) -> None:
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

        if self.iterations <= 2:
            raise ValueError("iterations must be > 2 for pygpubench")

        if self.num_trials <= 0:
            raise ValueError("num_trials must be > 0")

        if self.seed < 0:
            raise ValueError("seed must be >= 0")

        if not isinstance(self.discard_l2, bool):
            raise ValueError("discard_l2 must be a bool")
