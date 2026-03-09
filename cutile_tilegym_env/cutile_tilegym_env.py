from __future__ import annotations

import json
import re
from typing import Any

import verifiers as vf

from src.code_evaluator import CodeEvaluator
from src.config import FIXED_GPU, TileGymPyGpuBenchConfig
from src.rubric import TileGymPyGpuBenchRubric
from src.types import TileGymEvalResult
from src.utils import load_eval_dataset


CUTILE_CORE_DOCS = """
cuTile Core Notes (from NVIDIA cutile-python docs/samples):
- Import style: `import cuda.tile as ct`.
- Mark kernels with `@ct.kernel`.
- Kernels are not called directly from host Python. Launch with:
  `ct.launch(stream, grid, kernel_fn, (arg0, arg1, ...))`.
- Grid is 1D/2D/3D (for example `(grid_x, 1, 1)`).
- Use `ct.bid(dim)` to get block ids in tile code.
- Global arrays come from host tensors/arrays; PyTorch CUDA tensors are valid kernel args.
- Move data with `ct.load(...)` / `ct.store(...)`.
  Example:
  `tile = ct.load(A, index=(bid0, bid1), shape=(tm, tn))`
  `ct.store(C, index=(bid0, bid1), tile=tile)`
- Tile shapes are compile-time values and tile dimensions should be powers of two.
- For compile-time scalar kernel params, annotate with `ct.Constant[int]`.
- Useful ops: `ct.cdiv`, `ct.num_tiles`, `ct.full`, `ct.zeros`, `ct.astype`, `ct.mma`, `ct.matmul`.
- Python subset in tile code: control flow is supported; do not rely on exceptions/coroutines/lambdas.
""".strip()

CUTILE_MINI_EXAMPLES = """
Minimal cutile pattern 1 (vector add):
```python
import cuda.tile as ct

TILE = 128

@ct.kernel
def vec_add_kernel(a, b, out):
    bid = ct.bid(0)
    a_t = ct.load(a, index=(bid,), shape=(TILE,))
    b_t = ct.load(b, index=(bid,), shape=(TILE,))
    ct.store(out, index=(bid,), tile=a_t + b_t)
```

Minimal cutile pattern 2 (matmul wrapper + run):
```python
import cuda.tile as ct
import torch

ConstInt = ct.Constant[int]

@ct.kernel
def matmul_kernel(A, B, C, tm: ConstInt, tn: ConstInt, tk: ConstInt):
    bid_m = ct.bid(0)
    bid_n = ct.bid(1)
    k_tiles = ct.num_tiles(A, axis=1, shape=(tm, tk))
    acc = ct.full((tm, tn), 0, dtype=ct.float32)
    for k in range(k_tiles):
        a = ct.load(A, index=(bid_m, k), shape=(tm, tk), padding_mode=ct.PaddingMode.ZERO)
        b = ct.load(B, index=(k, bid_n), shape=(tk, tn), padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(a, b, acc)
    ct.store(C, index=(bid_m, bid_n), tile=ct.astype(acc, C.dtype))

def run(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    C = torch.empty((M, N), device=A.device, dtype=A.dtype)
    tm, tn, tk = 128, 128, 32
    grid = (ct.cdiv(M, tm), ct.cdiv(N, tn), 1)
    ct.launch(torch.cuda.current_stream(), grid, matmul_kernel, (A, B, C, tm, tn, tk))
    return C
```
""".strip()

SYSTEM_PROMPT = f"""
You are an expert GPU kernel developer working with CuTile.

Return your code inside <python>...</python> tags or a ```python fenced code block.

The code must be runnable Python with cutile (cuda.tile) and define run(...) with input names matching the definition exactly.
Use value-returning style: run(...) takes only definition inputs and returns outputs.
Do not include output tensors as run(...) parameters.
Do not use Triton or CuTeDSL.
Do not submit pseudocode or placeholders.

{CUTILE_CORE_DOCS}

{CUTILE_MINI_EXAMPLES}
""".strip()

FORMAT_ERROR_TEMPLATE = (
    "Return code wrapped in <python>...</python> tags or a ```python fenced code block.\n"
    "Include a full submission that defines run(...)."
)
MAX_FEEDBACK_LOG_LINES = 200


def _load_info_json_object(info: dict[str, Any], key: str) -> dict[str, Any] | None:
    raw = info.get(key)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def _load_info_json_array(info: dict[str, Any], key: str) -> list[Any] | None:
    raw = info.get(key)
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, list):
        return None
    return obj


def _resolve_axis_value(
    axis_name: str,
    definition_axes: dict[str, Any],
    workload_axes: dict[str, Any],
) -> int | None:
    axis_spec = definition_axes.get(axis_name)
    if isinstance(axis_spec, dict) and axis_spec.get("type") == "const":
        value = axis_spec.get("value")
        if isinstance(value, (int, float)):
            return int(value)

    workload_value = workload_axes.get(axis_name)
    if isinstance(workload_value, (int, float)):
        return int(workload_value)
    return None


def _format_shape(
    shape_spec: Any,
    definition_axes: dict[str, Any],
    workload_axes: dict[str, Any],
) -> str:
    if shape_spec is None:
        return "scalar"
    if not isinstance(shape_spec, list):
        return str(shape_spec)

    dims: list[str] = []
    for dim in shape_spec:
        if isinstance(dim, int):
            dims.append(str(dim))
            continue
        if isinstance(dim, str):
            axis_value = _resolve_axis_value(dim, definition_axes, workload_axes)
            dims.append(str(axis_value) if axis_value is not None else dim)
            continue
        dims.append(str(dim))
    return "[" + ", ".join(dims) + "]"


def _build_expected_output_hint(info: dict[str, Any]) -> str | None:
    definition_obj = _load_info_json_object(info, "definition_json")
    workload_obj = _load_info_json_object(info, "workload_json")
    workloads_obj = _load_info_json_array(info, "workloads_json")
    if definition_obj is None:
        return None

    outputs = definition_obj.get("outputs")
    definition_axes = definition_obj.get("axes")
    if workloads_obj is not None and len(workloads_obj) > 1:
        workload_axes: dict[str, Any] = {}
    else:
        workload_axes = workload_obj.get("axes") if isinstance(workload_obj, dict) else {}

    if not isinstance(outputs, dict) or not outputs:
        return None
    if not isinstance(definition_axes, dict):
        definition_axes = {}
    if not isinstance(workload_axes, dict):
        workload_axes = {}

    lines = ["expected_outputs:"]
    if isinstance(workloads_obj, list):
        lines.append(f"workloads_evaluated: {len(workloads_obj)}")
    for output_name, output_spec in outputs.items():
        if not isinstance(output_spec, dict):
            continue
        shape_text = _format_shape(output_spec.get("shape"), definition_axes, workload_axes)
        dtype_text = str(output_spec.get("dtype", "unknown"))
        lines.append(f"{output_name}: shape={shape_text}, dtype={dtype_text}")

    if len(lines) == 1:
        return None
    return "\n".join(lines)


def _tail_log_for_feedback(log_text: str) -> str:
    if not log_text:
        return ""

    lines = log_text.splitlines()
    total_lines = len(lines)

    tail_lines = lines[-MAX_FEEDBACK_LOG_LINES:] if total_lines > MAX_FEEDBACK_LOG_LINES else lines
    line_truncated = total_lines > len(tail_lines)

    tail_text = "\n".join(tail_lines)
    if not line_truncated:
        return tail_text

    return (
        f"[log truncated: showing last {len(tail_lines)} of {total_lines} lines]\n"
        f"{tail_text}"
    )


class TileGymPyGpuBenchParser(vf.Parser):
    def __init__(self):
        super().__init__()
        self._python_tag_pattern = re.compile(
            r"<python>\s*\n?(.*?)\n?\s*</python>",
            re.DOTALL | re.IGNORECASE,
        )
        self._fence_pattern = re.compile(
            r"```(?:python)?\s*\n?(.*?)```",
            re.DOTALL | re.IGNORECASE,
        )

    def parse_answer(self, completion: vf.Messages) -> str | None:
        if not completion:
            return ""

        last = completion[-1]
        content = ""
        if isinstance(last, dict):
            raw = last.get("content")
            if isinstance(raw, str):
                content = raw

        if not content.strip():
            return ""

        match = self._python_tag_pattern.search(content)
        if match is not None:
            return match.group(1).strip()

        match = self._fence_pattern.search(content)
        if match is not None:
            return match.group(1).strip()

        return content.strip()


class TileGymPyGpuBenchEnvironment(vf.MultiTurnEnv):
    def __init__(self, cfg: TileGymPyGpuBenchConfig, dataset):
        parser = TileGymPyGpuBenchParser()
        super().__init__(
            dataset=dataset,
            eval_dataset=dataset,
            system_prompt=SYSTEM_PROMPT,
            max_turns=cfg.num_turns,
            parser=parser,
            rubric=TileGymPyGpuBenchRubric(parser=parser),
        )
        self.cfg = cfg
        self.evaluator = CodeEvaluator(cfg)

    async def setup_state(self, state: vf.State, **kwargs):
        state["results"] = []
        state["last_result"] = None
        state["best_result"] = None
        return state

    async def add_model_response(
        self,
        state: vf.State,
        prompt_messages: vf.Messages,
        response: vf.ModelResponse,
    ):
        await super().add_model_response(state, prompt_messages, response)

        completion = state["trajectory"][-1]["completion"]
        code = self.parser.parse_answer(completion) or ""
        if not code.strip():
            result = TileGymEvalResult(
                status="COMPILE_ERROR",
                correctness_score=0.0,
                performance_score=0.0,
                is_correct=False,
                log=FORMAT_ERROR_TEMPLATE,
                environment={"gpu": FIXED_GPU},
            )
        else:
            result = await self.evaluator(
                info=state["info"],
                sources=[{"path": "main.py", "content": code}],
                entry_point="main.py::run",
            )

        state["results"].append(result)
        state["last_result"] = result
        if (not state["best_result"]) or result.score > state["best_result"].score:
            state["best_result"] = result

    async def env_response(self, messages: vf.Messages, state: vf.State, **kwargs) -> vf.Messages:
        result = state.get("last_result")
        if result is None:
            return [{"role": "user", "content": FORMAT_ERROR_TEMPLATE}]

        feedback = (
            f"status: {result.status}\n"
            f"correctness_score: {result.correctness_score}\n"
            f"performance_score: {result.performance_score}\n"
            f"reward: {result.score}\n"
        )
        if result.log:
            feedback += f"log:\n{_tail_log_for_feedback(result.log)}\n"
        if result.status == "INCORRECT_SHAPE":
            shape_hint = _build_expected_output_hint(state.get("info", {}))
            if shape_hint:
                feedback += f"{shape_hint}\n"

        feedback += (
            "\nSubmit the next attempt with code inside <python>...</python> tags or a ```python fenced code block. "
            "Keep run(...) signature exact and return outputs in order. "
            "Focus on fixing the error from the previous attempt."
        )

        return [{"role": "user", "content": feedback}]

    @vf.stop
    async def stop_condition(self, state: vf.State) -> bool:
        if self.cfg.stop_on_first_pass:
            last = state.get("last_result")
            if last is not None and bool(
                getattr(last, "is_correct", False)
                or getattr(last, "status", "") == "PASSED"
            ):
                return True
        return False


def load_environment(
    definitions: list[str] | None = None,
    workload_limit_per_definition: int | None = 8,
    input_size_bucketing: bool = True,
    num_turns: int = 4,
    stop_on_first_pass: bool = False,
    max_turns: int | None = None,
    iterations: int = 16,
    num_trials: int = 2,
    seed: int = 7,
    discard_l2: bool = True,
    rtol: float = 1e-2,
    atol: float = 1e-2,
) -> vf.Environment:
    effective_turns = max_turns if max_turns is not None else num_turns

    cfg = TileGymPyGpuBenchConfig(
        definitions=definitions,
        workload_limit_per_definition=workload_limit_per_definition,
        input_size_bucketing=input_size_bucketing,
        num_turns=effective_turns,
        stop_on_first_pass=stop_on_first_pass,
        iterations=iterations,
        num_trials=num_trials,
        seed=seed,
        discard_l2=discard_l2,
        rtol=rtol,
        atol=atol,
    )

    dataset = load_eval_dataset(cfg)
    return TileGymPyGpuBenchEnvironment(cfg=cfg, dataset=dataset)
