from dataclasses import dataclass

from src.types import TSuite, TFeedbackLoop


@dataclass
class BackendBenchConfig:
    """Configuration class for BackendBench.

    Attributes:
        suite (Literal["smoke", "opinfo", "torchbench", "facto"]): The test suite to use.
        ops (list[str] | None): List of specific ops to evaluate. If None, all ops in the suite are evaluated.
        gpu (str): Modal GPU target for benchmarking. Options are `T4`, `L4`, `A100`, `H100`, `H200`, `B200`.
        num_turns (int): Number of turns in the feedback loop.
        feedback_loop (Literal["until_correct", "until_max_turns", "none"]): How to handle the feedback loop. Options are:
            - "until_correct": Continue until the code is correct or max turns is reached.
            - "until_max_turns": Continue until max turns is reached.
            - "none": No feedback loop, only one turn is executed.

    Raises:
        ValueError: If an invalid feedback_loop is provided.
        ValueError: If feedback_loop is 'none' and num_turns > 1.
    """

    suite: TSuite = "torchbench"
    ops: list[str] | None = None
    gpu: str = "H100"
    num_turns: int = 1
    feedback_loop: TFeedbackLoop = "until_max_turns"

    SUPPORTED_GPUS = {"T4", "L4", "A100", "H100", "H200", "B200"}

    def __post_init__(self):
        if self.gpu not in self.SUPPORTED_GPUS:
            raise ValueError(
                f"Invalid gpu: {self.gpu}. Must be one of {sorted(self.SUPPORTED_GPUS)}."
            )

        if self.feedback_loop not in ["until_correct", "until_max_turns", "none"]:
            raise ValueError(
                f"Invalid feedback_loop: {self.feedback_loop}. Must be one of 'until_correct', 'until_max_turns', 'none'."
            )

        if self.feedback_loop == "none" and self.num_turns > 1:
            raise ValueError("If feedback_loop is 'none', num_turns must be 1.")
