from __future__ import annotations

from collections import Counter
import functools
import importlib.util
import json
import os
import tempfile
import traceback
from pathlib import Path
from statistics import mean
from typing import Any

import modal
from modal import App, Image

app = App("cutile-tilegym-env-runner")

cuda_version = "13.1.0"
cuda_tag = f"{cuda_version}-devel-ubuntu24.04"
PYGPUBENCH_PIP_INSTALL_CMD = os.environ.get(
    "PYGPUBENCH_PIP_INSTALL_CMD",
    "python -m pip install pygpubench --find-links "
    "https://github.com/ngc92/pygpubench/releases/latest/download/",
)

# Required for deterministic cuBLAS paths when pygpubench enables
# torch.use_deterministic_algorithms(True).
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

BUILD_AND_RUNTIME_ENV = {
    "CC": "gcc",
    "CXX": "g++",
    "CMAKE_C_COMPILER": "/usr/bin/gcc",
    "CMAKE_CXX_COMPILER": "/usr/bin/g++",
    "CUDAHOSTCXX": "g++",
    "CUDACXX": "/usr/local/cuda/bin/nvcc",
    "CMAKE_CUDA_COMPILER": "/usr/local/cuda/bin/nvcc",
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
}

cuda_image = (
    Image.from_registry(f"nvidia/cuda:{cuda_tag}", add_python="3.12")
    .apt_install("git", "gcc", "g++", "cmake", "ninja-build", "build-essential")
    .env(BUILD_AND_RUNTIME_ENV)
    .pip_install("packaging", "setuptools", "wheel", "numpy")
    .pip_install("torch==2.9.1", index_url="https://download.pytorch.org/whl/cu130")
    .pip_install("cuda-tile")
    .run_commands(PYGPUBENCH_PIP_INSTALL_CMD)
)


def _dtype_from_name(name: str):
    import torch

    table = {
        "float16": torch.float16,
        "half": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "int32": torch.int32,
        "int64": torch.int64,
        "bool": torch.bool,
    }
    lowered = name.strip().lower()
    if lowered not in table:
        raise ValueError(f"Unsupported dtype '{name}'")
    return table[lowered]


def _resolve_shape(shape_spec: Any, axes: dict[str, Any]) -> tuple[int, ...]:
    if not isinstance(shape_spec, list):
        raise ValueError(f"Expected list shape spec, got {type(shape_spec).__name__}")

    dims: list[int] = []
    for dim in shape_spec:
        if isinstance(dim, (int, float)):
            dims.append(int(dim))
            continue
        if isinstance(dim, str):
            value = axes.get(dim)
            if not isinstance(value, (int, float)):
                raise ValueError(f"Unknown/non-numeric axis '{dim}' in shape spec")
            dims.append(int(value))
            continue
        raise ValueError(f"Unsupported shape dimension type: {type(dim).__name__}")

    if any(value < 0 for value in dims):
        raise ValueError(f"Negative dimension in shape spec: {dims}")
    return tuple(dims)


def _build_scalar_input(input_spec: dict[str, Any], workload_input: dict[str, Any] | None) -> Any:
    import torch

    dtype = _dtype_from_name(str(input_spec.get("dtype", "float32")))
    value: Any = None

    if isinstance(workload_input, dict) and workload_input.get("type") == "scalar":
        value = workload_input.get("value")
    if value is None:
        value = input_spec.get("value")

    if value is None:
        if dtype in (torch.float16, torch.bfloat16, torch.float32):
            return 0.0
        if dtype == torch.bool:
            return False
        return 0

    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        return float(value)
    if dtype == torch.bool:
        return bool(value)
    return int(value)


def _build_random_tensor(
    shape: tuple[int, ...],
    dtype_name: str,
    generator,
):
    import torch

    dtype = _dtype_from_name(dtype_name)
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, device="cuda", dtype=torch.int32, generator=generator).to(torch.bool)
    if dtype in (torch.int32, torch.int64):
        return torch.randint(0, 16, shape, device="cuda", dtype=dtype, generator=generator)
    return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)


def _clone_args(args: list[Any]) -> list[Any]:
    import torch

    cloned: list[Any] = []
    for arg in args:
        if isinstance(arg, torch.Tensor):
            cloned.append(arg.clone())
        else:
            cloned.append(arg)
    return cloned


def _normalize_single_output(output: Any) -> tuple[Any | None, str | None]:
    import torch

    if isinstance(output, tuple):
        if len(output) != 1:
            return None, f"Expected one output tensor, got tuple length {len(output)}"
        output = output[0]

    if not isinstance(output, torch.Tensor):
        return None, f"run(...) must return a torch.Tensor, got {type(output).__name__}"

    return output, None


def _materialize_solution_sources(root: Path, solution: dict[str, Any]) -> tuple[Path, str]:
    sources = solution.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("Solution must include non-empty `sources`")

    for source in sources:
        if not isinstance(source, dict):
            continue
        path = source.get("path")
        content = source.get("content")
        if not isinstance(path, str) or not isinstance(content, str):
            continue
        if path.startswith("/"):
            raise ValueError("Source paths must be relative")
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    spec = solution.get("spec")
    if not isinstance(spec, dict):
        raise ValueError("Solution is missing `spec`")

    entry_point = spec.get("entry_point", "main.py::run")
    if not isinstance(entry_point, str) or "::" not in entry_point:
        raise ValueError("entry_point must be in format 'path.py::run'")

    entry_file, _, entry_fn = entry_point.partition("::")
    entry_path = root / entry_file
    if not entry_path.exists():
        raise FileNotFoundError(f"Entry point file not found: {entry_file}")
    return entry_path, entry_fn


def _write_reference_source(root: Path, definition: dict[str, Any]) -> Path:
    reference = definition.get("reference")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("Definition is missing non-empty `reference` code")

    path = root / "reference.py"
    path.write_text(reference, encoding="utf-8")
    return path


_RUN_CACHE: dict[tuple[str, str], Any] = {}


def _load_callable(path: str, fn_name: str) -> Any:
    key = (path, fn_name)
    cached = _RUN_CACHE.get(key)
    if cached is not None:
        return cached

    module_name = f"tilegym_eval_{abs(hash((path, fn_name)))}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module spec from {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, fn_name, None)
    if fn is None:
        raise AttributeError(f"Function '{fn_name}' not found in {path}")

    _RUN_CACHE[key] = fn
    return fn


def _build_inputs(definition: dict[str, Any], workload: dict[str, Any], seed: int) -> list[Any]:
    import torch

    axes = workload.get("axes")
    if not isinstance(axes, dict):
        raise ValueError("workload.axes must be an object")

    definition_inputs = definition.get("inputs")
    if not isinstance(definition_inputs, dict) or not definition_inputs:
        raise ValueError("definition.inputs must be a non-empty object")

    workload_inputs = workload.get("inputs")
    if not isinstance(workload_inputs, dict):
        workload_inputs = {}

    gen = torch.Generator(device="cuda")
    gen.manual_seed(int(seed))

    built_inputs: list[Any] = []
    for input_name, input_spec_raw in definition_inputs.items():
        if not isinstance(input_spec_raw, dict):
            raise ValueError(f"definition.inputs['{input_name}'] must be an object")
        input_spec = input_spec_raw
        workload_input = workload_inputs.get(input_name)
        if not isinstance(workload_input, dict):
            workload_input = None

        shape_spec = input_spec.get("shape")
        if shape_spec is None:
            built_inputs.append(_build_scalar_input(input_spec, workload_input))
            continue

        shape = _resolve_shape(shape_spec, axes)
        dtype_name = str(input_spec.get("dtype", "float32"))
        built_inputs.append(_build_random_tensor(shape, dtype_name, gen).contiguous())

    return built_inputs


def _max_errors(actual, expected) -> tuple[float, float]:
    import torch

    act = actual.to(torch.float32)
    exp = expected.to(torch.float32)
    abs_err = (act - exp).abs()
    max_abs = float(abs_err.max().item()) if abs_err.numel() else 0.0

    denom = torch.clamp(exp.abs(), min=1e-12)
    rel_err = abs_err / denom
    max_rel = float(rel_err.max().item()) if rel_err.numel() else 0.0
    return max_rel, max_abs


def _run_precheck(
    definition: dict[str, Any],
    workload: dict[str, Any],
    candidate_fn: Any,
    reference_fn: Any,
    rtol: float,
    atol: float,
    seed: int,
) -> dict[str, Any]:
    import torch

    try:
        inputs = _build_inputs(definition, workload, seed)
        expected_raw = reference_fn(*_clone_args(inputs))
        expected, expected_error = _normalize_single_output(expected_raw)
        if expected_error is not None:
            return {
                "status": "RUNTIME_ERROR",
                "log": f"Reference output error: {expected_error}",
                "max_relative_error": None,
                "max_absolute_error": None,
            }

        actual_raw = candidate_fn(*_clone_args(inputs))
        actual, actual_error = _normalize_single_output(actual_raw)
        if actual_error is not None:
            return {
                "status": "RUNTIME_ERROR",
                "log": actual_error,
                "max_relative_error": None,
                "max_absolute_error": None,
            }

        if actual.shape != expected.shape:
            return {
                "status": "INCORRECT_SHAPE",
                "log": f"Expected shape {tuple(expected.shape)}, got {tuple(actual.shape)}",
                "max_relative_error": None,
                "max_absolute_error": None,
            }

        if actual.dtype != expected.dtype:
            return {
                "status": "INCORRECT_DTYPE",
                "log": f"Expected dtype {expected.dtype}, got {actual.dtype}",
                "max_relative_error": None,
                "max_absolute_error": None,
            }

        max_rel, max_abs = _max_errors(actual, expected)
        if not torch.allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True):
            return {
                "status": "INCORRECT_NUMERICAL",
                "log": (
                    f"Output mismatch (rtol={rtol}, atol={atol}). "
                    f"max_relative_error={max_rel:.6e}, max_absolute_error={max_abs:.6e}"
                ),
                "max_relative_error": max_rel,
                "max_absolute_error": max_abs,
            }

        return {
            "status": "PASSED",
            "log": "",
            "max_relative_error": max_rel,
            "max_absolute_error": max_abs,
        }
    except Exception:
        return {
            "status": "RUNTIME_ERROR",
            "log": traceback.format_exc(),
            "max_relative_error": None,
            "max_absolute_error": None,
        }


def _kernel_generator_from_path(run_path: str):
    import torch

    run_fn = _load_callable(run_path, "run")

    def _kernel(kernel_args):
        out_buf = kernel_args[0]
        inputs = kernel_args[1:]
        out_raw = run_fn(*inputs)
        out, out_error = _normalize_single_output(out_raw)
        if out_error is not None:
            raise RuntimeError(out_error)
        if out.shape != out_buf.shape:
            raise RuntimeError(f"Output shape mismatch in benchmark. expected={tuple(out_buf.shape)} got={tuple(out.shape)}")
        if out.dtype != out_buf.dtype:
            raise RuntimeError(f"Output dtype mismatch in benchmark. expected={out_buf.dtype} got={out.dtype}")
        out_buf.copy_(out)

    return _kernel


def _test_generator_from_spec(
    *,
    definition_json: str,
    workload_json: str,
    reference_run_path: str,
    rtol: float,
    atol: float,
    seed: int,
):
    import torch

    definition = json.loads(definition_json)
    workload = json.loads(workload_json)

    reference_fn = _load_callable(reference_run_path, "run")
    inputs = _build_inputs(definition, workload, seed)

    expected_raw = reference_fn(*_clone_args(inputs))
    expected, expected_error = _normalize_single_output(expected_raw)
    if expected_error is not None:
        raise RuntimeError(f"Reference output error in test generator: {expected_error}")

    expected = expected.contiguous()
    out = torch.empty_like(expected).contiguous()

    return (out, *inputs), (expected, float(rtol), float(atol))


def _valid_times_us(times: list[Any]) -> list[float]:
    values: list[float] = []
    for value in times:
        if isinstance(value, (float, int)):
            values.append(float(value))
    return values


def _run_isolated_benchmark(
    run_path: str,
    test_args: dict[str, Any],
    iterations: int,
    trial_seed: int,
    discard_l2: bool,
    role: str,
):
    import pygpubench

    try:
        return pygpubench.do_bench_isolated(
            functools.partial(_kernel_generator_from_path, run_path),
            _test_generator_from_spec,
            test_args,
            repeats=iterations,
            seed=trial_seed,
            discard=discard_l2,
        )
    except Exception as exc:
        raise RuntimeError(f"{role} benchmark failed in pygpubench.do_bench_isolated: {exc}") from exc


def _run_benchmark_trial(
    definition: dict[str, Any],
    workload: dict[str, Any],
    candidate_run_path: str,
    reference_run_path: str,
    trial_seed: int,
    iterations: int,
    discard_l2: bool,
    rtol: float,
    atol: float,
) -> tuple[float, float]:
    test_args = {
        "definition_json": json.dumps(definition),
        "workload_json": json.dumps(workload),
        "reference_run_path": reference_run_path,
        "rtol": float(rtol),
        "atol": float(atol),
    }

    candidate_result = _run_isolated_benchmark(
        run_path=candidate_run_path,
        test_args=test_args,
        iterations=iterations,
        trial_seed=trial_seed,
        discard_l2=discard_l2,
        role="candidate",
    )
    baseline_result = _run_isolated_benchmark(
        run_path=reference_run_path,
        test_args=test_args,
        iterations=iterations,
        trial_seed=trial_seed,
        discard_l2=discard_l2,
        role="baseline",
    )

    if candidate_result.errors not in (None, 0):
        raise RuntimeError(f"Candidate benchmark produced {candidate_result.errors} correctness errors")
    if baseline_result.errors not in (None, 0):
        raise RuntimeError(f"Baseline benchmark produced {baseline_result.errors} correctness errors")

    candidate_times = _valid_times_us(candidate_result.time_us)
    baseline_times = _valid_times_us(baseline_result.time_us)

    if len(candidate_times) < 3:
        raise RuntimeError("Candidate benchmark returned fewer than 3 timing points")
    if len(baseline_times) < 3:
        raise RuntimeError("Baseline benchmark returned fewer than 3 timing points")

    candidate_ms = mean(candidate_times) / 1000.0
    baseline_ms = mean(baseline_times) / 1000.0

    if candidate_ms <= 0.0 or baseline_ms <= 0.0:
        raise RuntimeError("Benchmark produced non-positive latency")

    return candidate_ms, baseline_ms


def _aggregate_status(statuses: list[str]) -> str:
    if statuses and all(status == "PASSED" for status in statuses):
        return "PASSED"
    for status in (
        "COMPILE_ERROR",
        "RUNTIME_ERROR",
        "INCORRECT_SHAPE",
        "INCORRECT_DTYPE",
        "INCORRECT_NUMERICAL",
    ):
        if status in statuses:
            return status
    return "RUNTIME_ERROR"


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _eval_single_workload(
    definition: dict[str, Any],
    workload: dict[str, Any],
    candidate_fn: Any,
    reference_fn: Any,
    candidate_run_path: str,
    reference_run_path: str,
    cfg: dict[str, Any],
    workload_index: int,
) -> dict[str, Any]:
    base_seed = int(cfg.get("seed", 7)) + workload_index * 1000
    rtol = float(cfg.get("rtol", 1e-2))
    atol = float(cfg.get("atol", 1e-2))

    precheck = _run_precheck(
        definition=definition,
        workload=workload,
        candidate_fn=candidate_fn,
        reference_fn=reference_fn,
        rtol=rtol,
        atol=atol,
        seed=base_seed,
    )
    if precheck["status"] != "PASSED":
        return {
            "status": precheck["status"],
            "latency_ms": None,
            "reference_latency_ms": None,
            "speedup_factor": None,
            "max_relative_error": precheck.get("max_relative_error"),
            "max_absolute_error": precheck.get("max_absolute_error"),
            "log": precheck.get("log", ""),
        }

    num_trials = int(cfg.get("num_trials", 2))
    iterations = int(cfg.get("iterations", 16))
    discard_l2 = bool(cfg.get("discard_l2", True))

    candidate_latencies: list[float] = []
    baseline_latencies: list[float] = []

    try:
        for trial_idx in range(num_trials):
            candidate_ms, baseline_ms = _run_benchmark_trial(
                definition=definition,
                workload=workload,
                candidate_run_path=candidate_run_path,
                reference_run_path=reference_run_path,
                trial_seed=base_seed + trial_idx,
                iterations=iterations,
                discard_l2=discard_l2,
                rtol=rtol,
                atol=atol,
            )
            candidate_latencies.append(candidate_ms)
            baseline_latencies.append(baseline_ms)
    except Exception:
        return {
            "status": "RUNTIME_ERROR",
            "latency_ms": None,
            "reference_latency_ms": None,
            "speedup_factor": None,
            "max_relative_error": precheck.get("max_relative_error"),
            "max_absolute_error": precheck.get("max_absolute_error"),
            "log": traceback.format_exc(),
        }

    latency_ms = _mean_or_none(candidate_latencies)
    reference_latency_ms = _mean_or_none(baseline_latencies)
    if latency_ms is None or reference_latency_ms is None or latency_ms <= 0.0:
        return {
            "status": "RUNTIME_ERROR",
            "latency_ms": latency_ms,
            "reference_latency_ms": reference_latency_ms,
            "speedup_factor": None,
            "max_relative_error": precheck.get("max_relative_error"),
            "max_absolute_error": precheck.get("max_absolute_error"),
            "log": "Invalid latency measurement",
        }

    speedup = reference_latency_ms / latency_ms
    return {
        "status": "PASSED",
        "latency_ms": latency_ms,
        "reference_latency_ms": reference_latency_ms,
        "speedup_factor": float(speedup),
        "max_relative_error": precheck.get("max_relative_error"),
        "max_absolute_error": precheck.get("max_absolute_error"),
        "log": "",
    }


def _eval_tilegym_once(
    definition,
    solution,
    workloads=None,
    workload=None,
    benchmark_config=None,
) -> dict[str, Any]:
    definition_obj = definition if isinstance(definition, dict) else {}
    if not isinstance(definition_obj, dict):
        raise ValueError("definition must be an object")

    if workloads is None:
        workloads = [workload]
    if isinstance(workloads, dict):
        workloads = [workloads]
    if not isinstance(workloads, list) or not workloads:
        raise ValueError("Expected non-empty `workloads` list (or legacy `workload`).")

    workload_objs = [w for w in workloads if isinstance(w, dict)]
    if not workload_objs:
        raise ValueError("No valid workload objects provided")

    if not isinstance(solution, dict):
        raise ValueError("solution must be an object")

    cfg = benchmark_config if isinstance(benchmark_config, dict) else {}

    with tempfile.TemporaryDirectory(prefix="tilegym_pygpubench_eval_") as tmpdir:
        root = Path(tmpdir)
        candidate_entry_path, candidate_entry_fn = _materialize_solution_sources(root, solution)
        reference_path = _write_reference_source(root, definition_obj)

        try:
            candidate_fn = _load_callable(str(candidate_entry_path), candidate_entry_fn)
        except SyntaxError:
            return {
                "status": "COMPILE_ERROR",
                "correctness_score": 0.0,
                "performance_score": 0.0,
                "latency_ms": None,
                "reference_latency_ms": None,
                "speedup_factor": None,
                "max_relative_error": None,
                "max_absolute_error": None,
                "log": traceback.format_exc(),
                "environment": {"gpu": "B200", "benchmarker": "pygpubench", "cuda": cuda_version},
            }
        except Exception:
            return {
                "status": "COMPILE_ERROR",
                "correctness_score": 0.0,
                "performance_score": 0.0,
                "latency_ms": None,
                "reference_latency_ms": None,
                "speedup_factor": None,
                "max_relative_error": None,
                "max_absolute_error": None,
                "log": traceback.format_exc(),
                "environment": {"gpu": "B200", "benchmarker": "pygpubench", "cuda": cuda_version},
            }

        try:
            reference_fn = _load_callable(str(reference_path), "run")
        except Exception:
            return {
                "status": "RUNTIME_ERROR",
                "correctness_score": 0.0,
                "performance_score": 0.0,
                "latency_ms": None,
                "reference_latency_ms": None,
                "speedup_factor": None,
                "max_relative_error": None,
                "max_absolute_error": None,
                "log": f"Failed to load reference callable:\n{traceback.format_exc()}",
                "environment": {"gpu": "B200", "benchmarker": "pygpubench", "cuda": cuda_version},
            }

        evaluated: list[tuple[dict[str, Any], dict[str, Any]]] = []
        first_failure: tuple[dict[str, Any], dict[str, Any]] | None = None

        for workload_idx, workload_obj in enumerate(workload_objs):
            result = _eval_single_workload(
                definition=definition_obj,
                workload=workload_obj,
                candidate_fn=candidate_fn,
                reference_fn=reference_fn,
                candidate_run_path=str(candidate_entry_path),
                reference_run_path=str(reference_path),
                cfg=cfg,
                workload_index=workload_idx,
            )
            evaluated.append((workload_obj, result))
            status = result.get("status", "RUNTIME_ERROR")
            print(
                "Evaluated workload"
                f" definition={definition_obj.get('name')}"
                f" uuid={workload_obj.get('uuid')}"
                f" status={status}"
            )
            if status != "PASSED":
                first_failure = (workload_obj, result)
                break

    statuses = [str(r.get("status", "RUNTIME_ERROR")) for _, r in evaluated]
    aggregate_status = _aggregate_status(statuses)
    all_passed = aggregate_status == "PASSED" and len(evaluated) == len(workload_objs)

    speedups = [
        max(float(r.get("speedup_factor", 0.0)), 0.0)
        for _, r in evaluated
        if isinstance(r.get("speedup_factor"), (float, int))
    ]
    avg_speedup_factor = _mean_or_none(speedups)
    avg_speedup_factor = max(avg_speedup_factor or 0.0, 0.0)

    performance_score = (
        avg_speedup_factor / (1.0 + avg_speedup_factor) if all_passed else 0.0
    )
    correctness_score = 1.0 if all_passed else 0.0

    latency_values = [
        float(r["latency_ms"])
        for _, r in evaluated
        if isinstance(r.get("latency_ms"), (float, int))
    ]
    reference_latency_values = [
        float(r["reference_latency_ms"])
        for _, r in evaluated
        if isinstance(r.get("reference_latency_ms"), (float, int))
    ]
    rel_error_values = [
        float(r["max_relative_error"])
        for _, r in evaluated
        if isinstance(r.get("max_relative_error"), (float, int))
    ]
    abs_error_values = [
        float(r["max_absolute_error"])
        for _, r in evaluated
        if isinstance(r.get("max_absolute_error"), (float, int))
    ]

    status_counts = Counter(statuses)
    status_counts_text = ", ".join(
        f"{status}={count}" for status, count in sorted(status_counts.items())
    )
    summary_lines = [f"status_counts: {status_counts_text}"]
    summary_lines.append(f"workloads_requested: {len(workload_objs)}")
    summary_lines.append(f"workloads_evaluated: {len(evaluated)}")

    if all_passed:
        summary_lines.append(f"avg_speedup_factor: {avg_speedup_factor:.6f}")
    else:
        failed = first_failure
        if failed is None and evaluated:
            for workload_obj, result in evaluated:
                if result.get("status") != "PASSED":
                    failed = (workload_obj, result)
                    break
        if failed is not None:
            failed_workload, failed_result = failed
            summary_lines.append(f"first_failed_workload_uuid: {failed_workload.get('uuid')}")
            failed_log = str(failed_result.get("log", "")).strip()
            if failed_log:
                summary_lines.append("first_failed_log:")
                summary_lines.append(failed_log)

    return {
        "status": aggregate_status,
        "correctness_score": correctness_score,
        "performance_score": performance_score,
        "latency_ms": _mean_or_none(latency_values),
        "reference_latency_ms": _mean_or_none(reference_latency_values),
        "speedup_factor": avg_speedup_factor if all_passed else None,
        "max_relative_error": max(rel_error_values) if rel_error_values else None,
        "max_absolute_error": max(abs_error_values) if abs_error_values else None,
        "log": "\n".join(summary_lines),
        "environment": {
            "gpu": "B200",
            "benchmarker": "pygpubench",
            "cuda": cuda_version,
        },
    }


app.function(
    gpu="B200",
    image=cuda_image,
    name="eval_cutile_tilegym_b200",
    timeout=900,
    max_containers=30,
)(modal.concurrent(max_inputs=1, target_inputs=1)(_eval_tilegym_once))


@app.local_entrypoint()
def smoke() -> None:
    print("cutile-tilegym-env-runner is importable and app is configured.")
