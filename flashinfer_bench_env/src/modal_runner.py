from __future__ import annotations
from collections import Counter
import shutil
import tempfile
from pathlib import Path
from typing import Any

import modal
from modal import App, Image

app = App("flashinfer-bench-env-runner")

cuda_version = "13.0.0"
cuda_tag = f"{cuda_version}-devel-ubuntu24.04"

cuda_image = (
    Image.from_registry(f"nvidia/cuda:{cuda_tag}", add_python="3.12")
    .apt_install("git", "gcc", "g++")
    .pip_install(
        "huggingface_hub",
        "safetensors",
        "flashinfer-bench @ git+https://github.com/flashinfer-ai/flashinfer-bench.git",
    )
)


def _write_minimal_trace_set(
    root: Path,
    definition: Any,
    workloads: list[Any],
    solution: Any,
) -> None:
    from flashinfer_bench.data import Trace, save_json_file, save_jsonl_file

    workload_traces = [Trace(definition=definition.name, workload=workload) for workload in workloads]

    save_json_file(
        definition,
        root / "definitions" / definition.op_type / f"{definition.name}.json",
    )
    save_json_file(
        solution,
        root / "solutions" / definition.op_type / f"{solution.name}.json",
    )
    save_jsonl_file(
        workload_traces,
        root / "workloads" / definition.op_type / f"{definition.name}.jsonl",
    )


def _collect_safetensors_paths(workload: Any) -> list[str]:
    if hasattr(workload, "model_dump"):
        workload = workload.model_dump(mode="json")
    if not isinstance(workload, dict):
        return []
    inputs = workload.get("inputs")
    if not isinstance(inputs, dict):
        return []

    paths: set[str] = set()
    for desc in inputs.values():
        if not isinstance(desc, dict):
            continue
        if desc.get("type") != "safetensors":
            continue
        raw_path = desc.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            continue
        rel = raw_path
        if rel.startswith("./"):
            rel = rel[2:]
        if rel.startswith("/"):
            # Absolute paths are not portable across Modal containers.
            continue
        paths.add(rel)
    return sorted(paths)


def _expand_blob_path_candidates(rel_path: str) -> list[str]:
    candidates = [rel_path]
    parts = rel_path.split("/")
    # Some workload records use flat paths like:
    # blob/workloads/<op>/<definition>_<uuid>.safetensors
    # while dataset storage may use:
    # blob/workloads/<op>/<definition>/<definition>_<uuid>.safetensors
    if len(parts) == 4 and parts[0] == "blob" and parts[1] == "workloads":
        filename = parts[3]
        if filename.endswith(".safetensors"):
            stem = filename[: -len(".safetensors")]
            if "_" in stem:
                definition_name, _uuid_tail = stem.rsplit("_", 1)
                nested_path = "/".join([parts[0], parts[1], parts[2], definition_name, filename])
                if nested_path not in candidates:
                    candidates.append(nested_path)
    return candidates


def _materialize_workload_blobs(root: Path, workloads: list[Any], dataset_repo: str) -> None:
    from huggingface_hub import snapshot_download

    rel_paths_set: set[str] = set()
    for workload in workloads:
        rel_paths_set.update(_collect_safetensors_paths(workload))
    rel_paths = sorted(rel_paths_set)
    if not rel_paths:
        return

    allow_patterns: set[str] = set()
    for rel in rel_paths:
        allow_patterns.update(_expand_blob_path_candidates(rel))

    dataset_root = Path(
        snapshot_download(
            repo_id=dataset_repo,
            repo_type="dataset",
            allow_patterns=sorted(allow_patterns),
        )
    )

    for rel in rel_paths:
        src = None
        candidates = _expand_blob_path_candidates(rel)
        for candidate in candidates:
            candidate_src = dataset_root / candidate
            if candidate_src.exists():
                src = candidate_src
                break
        if src is None:
            raise FileNotFoundError(
                "Required safetensors blob not found in dataset: "
                f"{rel}. tried={candidates}"
            )
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _collect_results(
    result_trace_set: Any,
    definition_name: str,
    solution_name: str,
) -> list[Any]:
    traces = result_trace_set.traces.get(definition_name, [])
    return [trace for trace in traces if trace.solution == solution_name]


def _aggregate_status(statuses: list[str]) -> str:
    if statuses and all(status == "PASSED" for status in statuses):
        return "PASSED"
    for status in (
        "COMPILE_ERROR",
        "RUNTIME_ERROR",
        "INCORRECT_SHAPE",
        "INCORRECT_DTYPE",
        "INCORRECT_NUMERICAL",
        "TIMEOUT",
    ):
        if status in statuses:
            return status
    return "RUNTIME_ERROR"


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / float(len(values))


def _eval_flashinfer_once(
    definition,
    solution,
    workloads=None,
    workload=None,
    dataset_repo: str = "flashinfer-ai/flashinfer-trace",
    benchmark_config=None,
) -> dict[str, Any]:
    from flashinfer_bench.bench import Benchmark, BenchmarkConfig
    from flashinfer_bench.data import Definition, Solution, TraceSet, Workload

    definition_model = Definition.model_validate(definition)
    if workloads is None:
        workloads = [workload]
    if isinstance(workloads, dict):
        workloads = [workloads]
    if not isinstance(workloads, list) or not workloads:
        raise ValueError("Expected non-empty `workloads` list (or legacy `workload`).")

    workload_models = [Workload.model_validate(workload_item) for workload_item in workloads]
    solution_model = Solution.model_validate(solution)

    cfg = benchmark_config or {}
    dataset_repo = str(cfg.get("dataset_repo", dataset_repo))
    bench_cfg = BenchmarkConfig(
        warmup_runs=int(cfg.get("warmup_runs", 1)),
        iterations=int(cfg.get("iterations", 50)),
        num_trials=int(cfg.get("num_trials", 2)),
        rtol=float(cfg.get("rtol", 1e-2)),
        atol=float(cfg.get("atol", 1e-2)),
        timeout_seconds=int(cfg.get("timeout_s", cfg.get("timeout_seconds", 120))),
        definitions=[definition_model.name],
        solutions=[solution_model.name],
    )

    evaluated_traces: list[Any] = []
    first_failure_trace: Any | None = None

    with tempfile.TemporaryDirectory(prefix="flashinfer_bench_eval_") as tmpdir:
        root = Path(tmpdir)
        _materialize_workload_blobs(root, workloads, dataset_repo)

        # Fail-fast mode: benchmark workloads one-by-one and stop on first failure.
        for workload_model in workload_models:
            _write_minimal_trace_set(root, definition_model, [workload_model], solution_model)
            trace_set = TraceSet.from_path(str(root))

            benchmark = Benchmark(trace_set, bench_cfg)
            try:
                result_trace_set = benchmark.run_all(dump_traces=False, resume=False)
            finally:
                benchmark.close()

            traces = _collect_results(
                result_trace_set=result_trace_set,
                definition_name=definition_model.name,
                solution_name=solution_model.name,
            )
            matched_trace = next(
                (
                    trace
                    for trace in traces
                    if getattr(trace.workload, "uuid", None) == workload_model.uuid
                ),
                None,
            )
            if matched_trace is None:
                raise RuntimeError(
                    "Benchmark did not return requested workload for solution. "
                    f"workload_uuid={workload_model.uuid}"
                )
            if matched_trace.evaluation is None:
                raise RuntimeError(
                    "Missing evaluation for requested workload. "
                    f"workload_uuid={workload_model.uuid}"
                )

            evaluated_traces.append(matched_trace)
            if matched_trace.evaluation.status.value != "PASSED":
                first_failure_trace = matched_trace
                break

    evals = [trace.evaluation for trace in evaluated_traces if trace.evaluation is not None]
    if not evals:
        raise RuntimeError("No evaluation results were produced")

    statuses = [evaluation.status.value for evaluation in evals]
    aggregate_status = _aggregate_status(statuses)
    all_passed = aggregate_status == "PASSED" and len(evaluated_traces) == len(workload_models)

    speedups = [
        max(float(evaluation.performance.speedup_factor), 0.0)
        for evaluation in evals
        if evaluation.performance is not None
    ]
    avg_speedup_factor = _mean_or_none(speedups)
    avg_speedup_factor = max(avg_speedup_factor or 0.0, 0.0)

    performance_score = (
        avg_speedup_factor / (1.0 + avg_speedup_factor) if all_passed else 0.0
    )
    correctness_score = 1.0 if all_passed else 0.0

    latency_values = [
        float(evaluation.performance.latency_ms)
        for evaluation in evals
        if evaluation.performance is not None
    ]
    reference_latency_values = [
        float(evaluation.performance.reference_latency_ms)
        for evaluation in evals
        if evaluation.performance is not None
    ]
    rel_error_values = [
        float(evaluation.correctness.max_relative_error)
        for evaluation in evals
        if evaluation.correctness is not None
    ]
    abs_error_values = [
        float(evaluation.correctness.max_absolute_error)
        for evaluation in evals
        if evaluation.correctness is not None
    ]

    status_counts = Counter(statuses)
    status_counts_text = ", ".join(
        f"{status}={count}" for status, count in sorted(status_counts.items())
    )
    summary_lines = [f"status_counts: {status_counts_text}"]
    if all_passed:
        summary_lines.append(f"avg_speedup_factor: {avg_speedup_factor:.6f}")
    else:
        first_failed_trace = first_failure_trace or next(
            (
                trace
                for trace in evaluated_traces
                if trace.evaluation is not None and trace.evaluation.status.value != "PASSED"
            ),
            None,
        )
        if first_failed_trace is not None and first_failed_trace.evaluation is not None:
            summary_lines.append(f"first_failed_workload_uuid: {first_failed_trace.workload.uuid}")
            failed_log = first_failed_trace.evaluation.log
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
        "environment": evals[0].environment.model_dump(mode="json") if evals else {},
    }


app.function(
    gpu="B200",
    image=cuda_image,
    name="eval_flashinfer_b200",
    timeout=600,
    max_containers=40,
)(modal.concurrent(max_inputs=1, target_inputs=1)(_eval_flashinfer_once))


@app.local_entrypoint()
def smoke() -> None:
    print("flashinfer-bench-env-runner is importable and app is configured.")
