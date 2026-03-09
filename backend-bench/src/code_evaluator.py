import asyncio
from dataclasses import dataclass, field

from src.config import BackendBenchConfig
from src.utils import modal_function


def _expected_fn_name(op_name: str) -> str:
    return op_name.replace(".", "__")


@dataclass
class CorrectnessResult:
    args: str
    is_correct: bool = False
    error_msg: str = ""
    error_type: str = ""
    traceback: str = ""
    max_abs_error: float | None = None
    max_rel_error: float | None = None


@dataclass
class PerformanceResult:
    args: str
    speedup: float | None = None
    benchmark_time_ms: float | None = None
    reference_time_ms: float | None = None
    error_msg: str = ""
    successfully_ran: bool = False


@dataclass
class CodeEvaluationResult:
    code: str
    feedback: str = ""
    correctness_results: list[CorrectnessResult] = field(default_factory=list)
    performance_results: list[PerformanceResult] = field(default_factory=list)
    correctness_score: float = 0.0
    performance_score: float = 0.0
    is_correct: bool = False

    @property
    def score(self) -> float:
        return self.correctness_score * self.performance_score


class CodeEvaluator:
    def __init__(self, cfg: BackendBenchConfig):
        self.cfg = cfg
        self.callable = modal_function("eval_code", cfg.gpu)

    @staticmethod
    def _parse_correctness_results(
        rows: list[dict],
    ) -> list[CorrectnessResult]:
        return [CorrectnessResult(**row) for row in rows]

    @staticmethod
    def _parse_performance_results(
        rows: list[dict],
    ) -> list[PerformanceResult]:
        return [PerformanceResult(**row) for row in rows]

    async def __call__(
        self, code: str | None, op_name: str, raw_op_name: str
    ) -> CodeEvaluationResult:
        payload = await asyncio.to_thread(
            self.callable.remote,
            suite_name=self.cfg.suite,
            ops=self.cfg.ops,
            code=code or "",
            op_name=op_name,
            file_name=f"{op_name}_kernel.py",
            expected_fn_name=_expected_fn_name(op_name),
            module_name=f"module_{op_name}",
            raw_op_name=raw_op_name,
        )

        return CodeEvaluationResult(
            code=payload["code"],
            feedback=payload["feedback"],
            correctness_results=self._parse_correctness_results(
                payload["correctness_results"]
            ),
            performance_results=self._parse_performance_results(
                payload["performance_results"]
            ),
            correctness_score=payload["correctness_score"],
            performance_score=payload["performance_score"],
            is_correct=payload["is_correct"],
        )
