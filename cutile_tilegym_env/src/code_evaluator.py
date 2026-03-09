from __future__ import annotations

import asyncio
import ast
import json
import re
from datetime import UTC, datetime
from typing import Any

from src.config import (
    FIXED_GPU,
    FIXED_LANGUAGE,
    FIXED_MODAL_APP_NAME,
    FIXED_MODAL_FUNCTION_PREFIX,
    TileGymPyGpuBenchConfig,
)
from src.types import TEvalStatus, TileGymEvalResult
from src.utils import build_solution_spec

_CUTILE_IMPORT_RE = re.compile(
    r"^\s*(?:import\s+cuda\.tile\b|from\s+cuda\s+import\s+tile\b|from\s+cuda\.tile\s+import\b)",
    re.MULTILINE,
)


class CodeEvaluator:
    def __init__(self, cfg: TileGymPyGpuBenchConfig):
        self.cfg = cfg

    def _modal_function_name(self) -> str:
        return f"{FIXED_MODAL_FUNCTION_PREFIX}_{FIXED_GPU.lower().split('-')[0]}"

    async def __call__(
        self,
        info: dict[str, Any],
        sources: list[dict[str, str]],
        entry_point: str = "main.py::run",
    ) -> TileGymEvalResult:
        if not sources:
            return TileGymEvalResult(
                status="COMPILE_ERROR",
                correctness_score=0.0,
                performance_score=0.0,
                is_correct=False,
                log="No submission content found. Provide at least one source file.",
                environment={"gpu": FIXED_GPU},
            )

        solution = build_solution_spec(
            definition_name=info["definition_name"],
            language=FIXED_LANGUAGE,
            gpu=FIXED_GPU,
            run_id=datetime.now(UTC).strftime("%Y%m%d%H%M%S"),
            sources=sources,
            entry_point=entry_point,
        )

        try:
            definition_obj = _load_json_field(info, "definition_json", "definition")
            workload_objs = _load_workloads_field(info)
            cutile_error = _validate_cutile_usage(sources=sources)
            if cutile_error is not None:
                return TileGymEvalResult(
                    status="COMPILE_ERROR",
                    correctness_score=0.0,
                    performance_score=0.0,
                    is_correct=False,
                    log=cutile_error,
                    environment={"gpu": FIXED_GPU},
                )
            signature_error = _validate_run_signature(
                sources=sources,
                entry_point=entry_point,
                expected_inputs=_extract_input_names(definition_obj),
            )
            if signature_error is not None:
                return TileGymEvalResult(
                    status="COMPILE_ERROR",
                    correctness_score=0.0,
                    performance_score=0.0,
                    is_correct=False,
                    log=signature_error,
                    environment={"gpu": FIXED_GPU},
                )
            payload = {
                "definition": definition_obj,
                "workloads": workload_objs,
                "solution": solution,
                "benchmark_config": {
                    "iterations": self.cfg.iterations,
                    "num_trials": self.cfg.num_trials,
                    "seed": self.cfg.seed,
                    "discard_l2": self.cfg.discard_l2,
                    "rtol": self.cfg.rtol,
                    "atol": self.cfg.atol,
                },
            }
            raw = await asyncio.to_thread(self._run_modal, payload)
            return self._normalize_result(raw)
        except Exception as exc:
            return TileGymEvalResult(
                status="RUNTIME_ERROR",
                correctness_score=0.0,
                performance_score=0.0,
                is_correct=False,
                log=f"Evaluation failed: {exc}",
                environment={"gpu": FIXED_GPU},
            )

    def _run_modal(self, payload: dict[str, Any]) -> dict[str, Any]:
        import modal

        fn = modal.Function.from_name(FIXED_MODAL_APP_NAME, self._modal_function_name())
        return fn.remote(**payload)

    def _normalize_result(self, raw: dict[str, Any]) -> TileGymEvalResult:
        status = str(raw.get("status", "RUNTIME_ERROR")).upper()
        normalized_status: TEvalStatus
        if status in {
            "PASSED",
            "INCORRECT_SHAPE",
            "INCORRECT_DTYPE",
            "INCORRECT_NUMERICAL",
            "RUNTIME_ERROR",
            "COMPILE_ERROR",
        }:
            normalized_status = status  # type: ignore[assignment]
        else:
            normalized_status = "RUNTIME_ERROR"

        correctness = raw.get("correctness_score")
        performance = raw.get("performance_score")

        if normalized_status == "PASSED":
            correctness_score = float(correctness if correctness is not None else 0.0)
            performance_score = float(performance if performance is not None else 0.0)
        elif normalized_status == "INCORRECT_NUMERICAL":
            correctness_score = float(correctness if correctness is not None else 0.0)
            performance_score = 0.0
        else:
            correctness_score = 0.0
            performance_score = 0.0

        return TileGymEvalResult(
            status=normalized_status,
            correctness_score=correctness_score,
            performance_score=performance_score,
            is_correct=normalized_status == "PASSED",
            latency_ms=_as_float_or_none(raw.get("latency_ms")),
            reference_latency_ms=_as_float_or_none(raw.get("reference_latency_ms")),
            speedup_factor=_as_float_or_none(raw.get("speedup_factor")),
            max_relative_error=_as_float_or_none(raw.get("max_relative_error")),
            max_absolute_error=_as_float_or_none(raw.get("max_absolute_error")),
            log=str(raw.get("log", "")),
            environment=raw.get("environment") or {"gpu": FIXED_GPU},
        )


def _as_float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_json_field(info: dict[str, Any], json_key: str, legacy_key: str) -> dict[str, Any]:
    raw_json = info.get(json_key)
    if isinstance(raw_json, str):
        parsed = json.loads(raw_json)
        if isinstance(parsed, dict):
            return parsed
        raise ValueError(f"{json_key} must decode to an object")

    legacy = info.get(legacy_key)
    if isinstance(legacy, dict):
        return legacy
    raise ValueError(f"Missing `{json_key}`/`{legacy_key}` in info payload")


def _load_workloads_field(info: dict[str, Any]) -> list[dict[str, Any]]:
    raw_workloads = info.get("workloads_json")
    if isinstance(raw_workloads, str):
        parsed = json.loads(raw_workloads)
        if not isinstance(parsed, list):
            raise ValueError("workloads_json must decode to a list")
        workloads = [item for item in parsed if isinstance(item, dict)]
        if not workloads:
            raise ValueError("workloads_json must contain at least one workload object")
        return workloads

    workload_obj = _load_json_field(info, "workload_json", "workload")
    return [workload_obj]


def _extract_input_names(definition_obj: dict[str, Any]) -> list[str]:
    inputs = definition_obj.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("Definition is missing `inputs` object")
    return list(inputs.keys())


def _validate_cutile_usage(sources: list[dict[str, str]]) -> str | None:
    for source in sources:
        content = source.get("content")
        if isinstance(content, str) and _CUTILE_IMPORT_RE.search(content):
            return None
    return (
        "Submission must use cutile (cuda.tile). "
        "Add an import such as `import cuda.tile as ct` and implement run(...) with cutile."
    )


def _validate_run_signature(
    sources: list[dict[str, str]],
    entry_point: str,
    expected_inputs: list[str],
) -> str | None:
    entry_file, _, entry_fn = entry_point.partition("::")
    if not entry_file or not entry_fn:
        return "entry_point must be in format 'path.py::function_name'"

    file_map = {src.get("path"): src.get("content", "") for src in sources}
    content = file_map.get(entry_file)
    if not isinstance(content, str):
        return f"entry_point file '{entry_file}' not found in sources"

    try:
        tree = ast.parse(content, filename=entry_file)
    except SyntaxError as exc:
        line = exc.lineno if exc.lineno is not None else "?"
        col = exc.offset if exc.offset is not None else "?"
        msg = exc.msg or "invalid syntax"
        return f"Python syntax error in '{entry_file}' at line {line}, column {col}: {msg}"

    fn_node = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_fn:
            fn_node = node
            break
    if fn_node is None:
        return f"Entry point function '{entry_fn}' not found in {entry_file}"

    args = []
    args.extend(arg.arg for arg in fn_node.args.posonlyargs)
    args.extend(arg.arg for arg in fn_node.args.args)

    if (
        fn_node.args.vararg is not None
        or fn_node.args.kwarg is not None
        or len(fn_node.args.kwonlyargs) > 0
    ):
        return (
            f"Invalid `{entry_fn}` signature. Expected parameters exactly: {expected_inputs}. "
            "Varargs/kwargs/keyword-only args are not allowed."
        )

    actual_inputs = args
    if actual_inputs != expected_inputs:
        return (
            f"Invalid `{entry_fn}` signature. Expected parameters exactly: {expected_inputs}. "
            f"Got: {actual_inputs}. Use value-returning style and do not include output tensors "
            "as function parameters."
        )

    return None
