from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from datasets import Dataset

from src.config import FIXED_LANGUAGE, FlashInferBenchConfig

_REGIME_LABELS = ("small", "medium", "large")


def to_dict(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if hasattr(value, "dict"):
        return value.dict()
    if isinstance(value, dict):
        return value
    if hasattr(value, "__dict__"):
        return dict(value.__dict__)
    return value


def _get_workload_id(workload_obj: Any) -> str:
    w = to_dict(workload_obj)
    if isinstance(w, dict):
        for key in ("uuid", "id", "name"):
            if key in w and w[key]:
                return str(w[key])
        digest = hashlib.sha1(json.dumps(w, sort_keys=True, default=str).encode()).hexdigest()
        return digest[:16]

    digest = hashlib.sha1(str(w).encode()).hexdigest()
    return digest[:16]


def _summarize_definition(definition: Any) -> dict:
    d = to_dict(definition)
    if not isinstance(d, dict):
        return {"name": str(definition), "inputs": [], "outputs": []}

    return {
        "name": d.get("name", "unknown_definition"),
        "axes": list((d.get("axes") or {}).keys()) if isinstance(d.get("axes"), dict) else [],
        "inputs": list((d.get("inputs") or {}).keys()) if isinstance(d.get("inputs"), dict) else [],
        "outputs": list((d.get("outputs") or {}).keys()) if isinstance(d.get("outputs"), dict) else [],
        "constraints": d.get("constraints", []),
    }


def _summarize_workloads(
    workloads: list[dict[str, Any]],
    regime_label: str | None = None,
    size_score_range: tuple[float, float] | None = None,
) -> dict:
    if not workloads:
        return {
            "num_workloads": 0,
            "example_axes": {},
            "example_inputs": [],
            "axis_ranges": {},
            "regime_label": regime_label,
            "size_score_range": size_score_range,
        }

    axis_values: dict[str, list[int]] = {}
    for workload in workloads:
        axes = workload.get("axes")
        if not isinstance(axes, dict):
            continue
        for axis_name, axis_value in axes.items():
            if isinstance(axis_value, (int, float)):
                axis_values.setdefault(axis_name, []).append(int(axis_value))

    axis_ranges: dict[str, dict[str, int]] = {}
    for axis_name, values in axis_values.items():
        if not values:
            continue
        axis_ranges[axis_name] = {"min": min(values), "max": max(values)}

    first_workload = workloads[0]
    first_axes = first_workload.get("axes", {})
    if not isinstance(first_axes, dict):
        first_axes = {}

    first_inputs = first_workload.get("inputs", {})
    input_keys = list(first_inputs.keys()) if isinstance(first_inputs, dict) else []
    return {
        "num_workloads": len(workloads),
        "example_axes": first_axes,
        "example_inputs": input_keys,
        "axis_ranges": axis_ranges,
        "regime_label": regime_label,
        "size_score_range": size_score_range,
    }


def _build_prompt(definition_summary: dict, workload_summary: dict, language: str) -> str:
    inputs = ", ".join(definition_summary.get("inputs", [])) or "<none>"
    outputs = ", ".join(definition_summary.get("outputs", [])) or "<none>"
    signature = f"run({inputs})"
    num_workloads = int(workload_summary.get("num_workloads", 0))
    example_axes = workload_summary.get("example_axes", {})
    axis_ranges = workload_summary.get("axis_ranges", {})
    regime_label = workload_summary.get("regime_label")

    if num_workloads <= 1:
        workload_lines = [
            f"Axes: {json.dumps(example_axes, sort_keys=True)}",
        ]
    else:
        workload_lines = [
            f"Workloads selected for this definition: {num_workloads}",
            f"Axis ranges across selected workloads: {json.dumps(axis_ranges, sort_keys=True)}",
            f"Example workload axes: {json.dumps(example_axes, sort_keys=True)}",
        ]
    if isinstance(regime_label, str) and regime_label:
        workload_lines.append(f"Workload size regime: {regime_label}")

    return (
        "Implement the kernel for the provided FlashInfer definition and workload set.\n"
        f"Definition: {definition_summary.get('name')}\n"
        f"Language target: {language}\n"
        f"Inputs (must match names exactly): {inputs}\n"
        f"Outputs: {outputs}\n"
        + "\n".join(workload_lines)
        + "\n"
        "Write valid runnable code with entrypoint `run(...)`.\n"
        f"Use value-returning style with EXACT signature: `{signature}`.\n"
        f"`run(...)` must return outputs in this order: `{outputs}`.\n"
        "Do NOT include output tensors as function parameters.\n"
        "Return code inside <python>...</python> tags or a ```python fenced code block."
    )


def build_solution_spec(
    definition_name: str,
    language: str,
    gpu: str,
    run_id: str,
    sources: list[dict[str, str]],
    entry_point: str = "main.py::run",
) -> dict:
    return {
        "name": f"prime_{definition_name}_{run_id}",
        "definition": definition_name,
        "author": "prime-rl",
        "spec": {
            "language": language,
            "entry_point": entry_point,
            "destination_passing_style": False,
            "target_hardware": [f"NVIDIA_{gpu}"],
        },
        "sources": sources,
    }


def _get_variable_axes(definition: Any) -> list[str]:
    definition_obj = to_dict(definition)
    if not isinstance(definition_obj, dict):
        return []
    axes = definition_obj.get("axes")
    if not isinstance(axes, dict):
        return []

    variable_axes: list[str] = []
    for axis_name, axis_spec in axes.items():
        if not isinstance(axis_name, str):
            continue
        if isinstance(axis_spec, dict):
            if axis_spec.get("type") == "var":
                variable_axes.append(axis_name)
        else:
            # Conservative fallback for legacy schemas where axis metadata is non-dict.
            variable_axes.append(axis_name)
    return variable_axes


def _workload_size_score(workload: dict[str, Any], variable_axes: list[str]) -> float:
    axes = workload.get("axes")
    if not isinstance(axes, dict):
        return 0.0

    axis_names = variable_axes if variable_axes else list(axes.keys())
    score = 0.0
    used_axes = 0

    for axis_name in axis_names:
        axis_value = axes.get(axis_name)
        if not isinstance(axis_value, (int, float)):
            continue
        score += math.log1p(max(float(axis_value), 0.0))
        used_axes += 1

    if used_axes > 0:
        return score

    # Fallback if variable axes are absent/non-numeric for this workload.
    for axis_value in axes.values():
        if not isinstance(axis_value, (int, float)):
            continue
        score += math.log1p(max(float(axis_value), 0.0))
    return score


def _bucket_workloads_by_size(
    definition: Any,
    workloads: list[dict[str, Any]],
) -> list[tuple[str, list[dict[str, Any]], tuple[float, float]]]:
    if not workloads:
        return []

    variable_axes = _get_variable_axes(definition)
    scored_workloads: list[tuple[float, str, int, dict[str, Any]]] = []
    for index, workload in enumerate(workloads):
        score = _workload_size_score(workload, variable_axes)
        workload_id = _get_workload_id(workload)
        scored_workloads.append((score, workload_id, index, workload))

    scored_workloads.sort(key=lambda item: (item[0], item[1], item[2]))
    num_workloads = len(scored_workloads)

    buckets: dict[int, list[tuple[float, str, int, dict[str, Any]]]] = {0: [], 1: [], 2: []}
    for rank, item in enumerate(scored_workloads):
        bucket_index = min(2, (rank * 3) // num_workloads)
        buckets[bucket_index].append(item)

    grouped: list[tuple[str, list[dict[str, Any]], tuple[float, float]]] = []
    for bucket_index, label in enumerate(_REGIME_LABELS):
        bucket_items = buckets[bucket_index]
        if not bucket_items:
            continue
        grouped.append(
            (
                label,
                [item[3] for item in bucket_items],
                (bucket_items[0][0], bucket_items[-1][0]),
            )
        )
    return grouped


def load_eval_dataset(cfg: FlashInferBenchConfig) -> Dataset:
    dataset_root = _download_dataset(cfg)
    definitions = _load_definitions(dataset_root)
    workloads_by_definition = _load_workloads(dataset_root)

    rows: list[dict[str, Any]] = []
    for definition_name in sorted(definitions):
        definition = definitions[definition_name]
        if cfg.definitions and definition_name not in cfg.definitions:
            continue
        workloads = workloads_by_definition.get(definition_name, [])
        if cfg.input_size_bucketing:
            workload_groups = _bucket_workloads_by_size(definition, workloads)
        else:
            workload_groups = [("all", workloads, (0.0, 0.0))]

        for regime_label, grouped_workloads, size_score_range in workload_groups:
            selected_workloads = (
                grouped_workloads
                if cfg.workload_limit_per_definition is None
                else grouped_workloads[: cfg.workload_limit_per_definition]
            )
            if not selected_workloads:
                continue

            definition_summary = _summarize_definition(definition)
            summary_regime = regime_label if cfg.input_size_bucketing else None
            summary_score_range = size_score_range if cfg.input_size_bucketing else None
            workload_summary = _summarize_workloads(
                selected_workloads,
                regime_label=summary_regime,
                size_score_range=summary_score_range,
            )
            representative_workload = selected_workloads[0]
            rows.append(
                {
                    "question": _build_prompt(definition_summary, workload_summary, FIXED_LANGUAGE),
                    "task": "flashinfer_bench",
                    "info": {
                        "definition_name": definition_name,
                        "workload_id": _get_workload_id(representative_workload),
                        "workload_count": len(selected_workloads),
                        "workload_regime": summary_regime,
                        # Keep raw JSON blobs to avoid HF Datasets struct-union expansion
                        # (which injects many unrelated keys as null across heterogeneous rows).
                        "definition_json": json.dumps(to_dict(definition)),
                        # Legacy single-workload field kept for backward compatibility.
                        "workload_json": json.dumps(to_dict(representative_workload)),
                        # New multi-workload payload used by evaluator/runner.
                        "workloads_json": json.dumps([to_dict(workload) for workload in selected_workloads]),
                    },
                }
            )

    if not rows:
        raise ValueError(
            "No dataset rows produced. Check dataset_repo contents and workload_limit_per_definition."
        )

    return Dataset.from_list(rows)


def _download_dataset(cfg: FlashInferBenchConfig) -> Path:
    from huggingface_hub import snapshot_download

    cache_dir = str(Path(cfg.dataset_cache_dir).expanduser())
    local_path = snapshot_download(
        repo_id=cfg.dataset_repo,
        repo_type="dataset",
        local_dir=cache_dir,
        ignore_patterns=["blob/**"],
    )
    return Path(local_path)


def _load_definitions(dataset_root: Path) -> dict[str, dict[str, Any]]:
    definitions: dict[str, dict[str, Any]] = {}
    for path in (dataset_root / "definitions").rglob("*.json"):
        try:
            definition = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        name = definition.get("name")
        if isinstance(name, str) and name:
            definitions[name] = definition
    return definitions


def _load_workloads(dataset_root: Path) -> dict[str, list[dict[str, Any]]]:
    workloads_by_definition: dict[str, list[dict[str, Any]]] = {}
    for path in (dataset_root / "workloads").rglob("*.jsonl"):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue

        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            if not isinstance(record, dict):
                continue

            definition_name = record.get("definition")
            workload = record.get("workload")
            if not isinstance(definition_name, str) or not isinstance(workload, dict):
                continue

            workloads_by_definition.setdefault(definition_name, []).append(workload)

    return workloads_by_definition
