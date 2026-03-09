from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

TEvalStatus = Literal[
    "PASSED",
    "INCORRECT_SHAPE",
    "INCORRECT_DTYPE",
    "INCORRECT_NUMERICAL",
    "RUNTIME_ERROR",
    "COMPILE_ERROR",
]


@dataclass
class FlashInferEvalResult:
    status: TEvalStatus
    correctness_score: float
    performance_score: float
    is_correct: bool
    latency_ms: float | None = None
    reference_latency_ms: float | None = None
    speedup_factor: float | None = None
    max_relative_error: float | None = None
    max_absolute_error: float | None = None
    log: str = ""
    environment: dict | None = None

    @property
    def score(self) -> float:
        return self.correctness_score * self.performance_score
