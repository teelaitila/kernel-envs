import modal
import modal.experimental
from modal import App, Image

app = App("backend-bench-env-runner")

cuda_version = "12.8.0"
flavor = "devel"
operating_sys = "ubuntu24.04"
tag = f"{cuda_version}-{flavor}-{operating_sys}"

MAX_CORRECTNESS_FAILURES = 3
MAX_PERF_FAILURES = 2
MAX_SUCCESS_PERF_TESTS = 2
MAX_ARGS_CHARS = 300
MAX_ERROR_CHARS = 800
MAX_TRACEBACK_CHARS = 1200
MAX_CODE_CHARS = 4000

cuda_image = (
    Image.from_registry(f"nvidia/cuda:{tag}", add_python="3.12")
    .apt_install("git", "gcc-13", "g++-13", "clang-18")
    .pip_install(
        "ninja~=1.11",
        "wheel~=0.45",
        "requests~=2.32.4",
        "packaging~=25.0",
        "numpy~=2.3",
        "pytest",
        "PyYAML",
    )
    .pip_install(
        "torch>=2.7.0,<2.8.0",
        "torchvision~=0.22",
        "torchaudio>=2.7.0,<2.8.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install("git+https://github.com/meta-pytorch/FACTO.git")
    .pip_install("git+https://github.com/meta-pytorch/BackendBench.git@main")
)


class MemoryCorruptedError(Exception):
    pass


def _import_backendbench():
    import torch
    from BackendBench.backends.llm import FeedbackInfo
    from BackendBench.eval import (
        CorrectnessTestResult,
        PerformanceTestResult,
        eval_one_op,
    )
    from BackendBench.kernel_templates import KernelTemplateManager
    from BackendBench.suite import (
        FactoTestSuite,
        OpInfoTestSuite,
        SmokeTestSuite,
        TorchBenchTestSuite,
    )
    from BackendBench.suite.torchbench import TorchBenchOpTest
    from BackendBench.utils import (
        compile_kernel_from_string,
        extract_operator_name,
        op_name_to_folder_name,
        serialize_args,
    )

    return {
        "torch": torch,
        "FeedbackInfo": FeedbackInfo,
        "CorrectnessTestResult": CorrectnessTestResult,
        "PerformanceTestResult": PerformanceTestResult,
        "eval_one_op": eval_one_op,
        "KernelTemplateManager": KernelTemplateManager,
        "FactoTestSuite": FactoTestSuite,
        "OpInfoTestSuite": OpInfoTestSuite,
        "SmokeTestSuite": SmokeTestSuite,
        "TorchBenchTestSuite": TorchBenchTestSuite,
        "TorchBenchOpTest": TorchBenchOpTest,
        "compile_kernel_from_string": compile_kernel_from_string,
        "extract_operator_name": extract_operator_name,
        "op_name_to_folder_name": op_name_to_folder_name,
        "serialize_args": serialize_args,
    }


def _get_suite(name: str, ops: list[str] | None, device: str):
    bb = _import_backendbench()
    torch = bb["torch"]
    suites = {
        "smoke": lambda: bb["SmokeTestSuite"],
        "opinfo": lambda: bb["OpInfoTestSuite"](
            f"opinfo_{device}_bfloat16",
            device,
            torch.bfloat16,
            filter=ops,
        ),
        "facto": lambda: bb["FactoTestSuite"](
            f"facto_{device}_bfloat16",
            device,
            torch.bfloat16,
            filter=ops,
        ),
        "torchbench": lambda: bb["TorchBenchTestSuite"](
            "torchbench",
            filter=ops,
        ),
    }
    return suites[name]()


def _build_dataset_impl(
    suite_name: str, ops: list[str] | None, device: str
) -> list[dict]:
    bb = _import_backendbench()
    suite = _get_suite(suite_name, ops, device)
    template_manager = bb["KernelTemplateManager"]()
    extract_operator_name = bb["extract_operator_name"]

    rows = []
    for op_test in suite:
        op = op_test.op
        op_str = str(op)
        op_name = extract_operator_name(op_str)
        prompt = template_manager.create_prompt(
            op_name,
            f"def {op_name}(*args, **kwargs) -> torch.Tensor:",
            f"Operation: {op_name}",
        )
        rows.append(
            {
                "question": prompt,
                "task": "backend_bench",
                "info": {
                    "op_name": op_name,
                    "raw_op_name": op_str,
                },
            }
        )
    return rows


def _serialize_correctness_result(result) -> dict:
    return {
        "args": result.args,
        "is_correct": result.is_correct,
        "error_msg": result.error_msg,
        "error_type": result.error_type,
        "traceback": result.traceback,
        "max_abs_error": result.max_abs_error,
        "max_rel_error": result.max_rel_error,
    }


def _serialize_performance_result(result) -> dict:
    return {
        "args": result.args,
        "speedup": result.speedup,
        "benchmark_time_ms": result.benchmark_time_ms,
        "reference_time_ms": result.reference_time_ms,
        "error_msg": result.error_msg,
        "successfully_ran": result.successfully_ran,
    }


def _placeholder_correctness_result(op_name: str, reason: str) -> dict:
    return {
        "args": "",
        "is_correct": False,
        "error_msg": reason,
        "error_type": f"{op_name} evaluation failed",
        "traceback": "",
        "max_abs_error": None,
        "max_rel_error": None,
    }


def _placeholder_performance_result(reason: str) -> dict:
    return {
        "args": "",
        "speedup": 0.0,
        "benchmark_time_ms": 0.0,
        "reference_time_ms": 0.0,
        "error_msg": reason,
        "successfully_ran": False,
    }


def _truncate_text(value: object, limit: int) -> str:
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n... (truncated)"


def _format_feedback_for_env(feedback_info) -> str:
    failed_tests = [r for r in feedback_info.correctness_results if not r.is_correct]
    failed_perf_tests = [r for r in feedback_info.performance_results if not r.successfully_ran]
    successful_perf_tests = [
        r for r in feedback_info.performance_results if r.successfully_ran
    ]
    parts = []

    if feedback_info.compilation_error:
        parts.append("COMPILATION ERROR:")
        parts.append(_truncate_text(feedback_info.compilation_error, MAX_ERROR_CHARS))
        parts.append("")
        parts.append("Fix the compilation error and try again.")
    elif failed_tests or failed_perf_tests:
        parts.append("Below are the errors from running the kernel.\n")

        if failed_tests:
            parts.append("CORRECTNESS FAILURES:")
            for i, result in enumerate(failed_tests[:MAX_CORRECTNESS_FAILURES], start=1):
                parts.append(f"\nTest Case {i}:")
                parts.append(f"Input: {_truncate_text(result.args, MAX_ARGS_CHARS)}")
                parts.append(f"Error: {_truncate_text(result.error_msg, MAX_ERROR_CHARS)}")
                if result.error_type:
                    parts.append(f"Error Type: {result.error_type}")
                if result.max_abs_error is not None:
                    parts.append(f"Max Absolute Error: {result.max_abs_error}")
                if result.max_rel_error is not None:
                    parts.append(f"Max Relative Error: {result.max_rel_error}")
                if result.traceback:
                    parts.append(
                        "Traceback:\n"
                        + _truncate_text(result.traceback, MAX_TRACEBACK_CHARS)
                    )

            omitted = len(failed_tests) - MAX_CORRECTNESS_FAILURES
            if omitted > 0:
                parts.append(f"\n{omitted} additional correctness failures omitted.")

        if failed_perf_tests:
            parts.append("\nPERFORMANCE FAILURES:")
            for i, result in enumerate(failed_perf_tests[:MAX_PERF_FAILURES], start=1):
                parts.append(f"\nPerformance Test {i}:")
                parts.append(f"Input: {_truncate_text(result.args, MAX_ARGS_CHARS)}")
                parts.append(f"Error: {_truncate_text(result.error_msg, MAX_ERROR_CHARS)}")

            omitted = len(failed_perf_tests) - MAX_PERF_FAILURES
            if omitted > 0:
                parts.append(f"\n{omitted} additional performance failures omitted.")

        parts.append(
            "\nAnalyze the failures above and generate a corrected version of the kernel."
        )
    else:
        parts.append(
            "The kernel passed all tests. Improve performance while maintaining correctness.\n"
        )

        if successful_perf_tests:
            parts.append(f"Overall Speedup: {feedback_info.overall_speedup:.2f}")
            parts.append("\nPerformance results:")
            for i, result in enumerate(
                successful_perf_tests[:MAX_SUCCESS_PERF_TESTS], start=1
            ):
                parts.append(f"\nPerformance Test {i}:")
                parts.append(f"Input: {_truncate_text(result.args, MAX_ARGS_CHARS)}")
                parts.append(f"Speedup: {result.speedup}")
                parts.append(f"Benchmark Time: {result.benchmark_time_ms}")
                parts.append(f"Reference Time: {result.reference_time_ms}")

            omitted = len(successful_perf_tests) - MAX_SUCCESS_PERF_TESTS
            if omitted > 0:
                parts.append(f"\n{omitted} additional performance results omitted.")

        parts.append(
            "\nAnalyze the results above and generate a faster kernel without breaking correctness."
        )

    if feedback_info.kernel_code:
        parts.append(
            "\nBelow is the code that produced these results.\n```python\n"
            + _truncate_text(feedback_info.kernel_code, MAX_CODE_CHARS)
            + "\n```"
        )

    return "\n".join(parts)


def _default_correctness_results(op_test, reason: str) -> list:
    bb = _import_backendbench()
    CorrectnessTestResult = bb["CorrectnessTestResult"]
    extract_operator_name = bb["extract_operator_name"]
    serialize_args = bb["serialize_args"]
    return [
        CorrectnessTestResult(
            op_name=extract_operator_name(str(op_test.op)),
            args=serialize_args(test.args, test.kwargs),
            is_correct=False,
            error_msg=reason,
            test_type="correctness",
        )
        for test in op_test.correctness_tests
    ]


def _default_performance_results(op_test, reason: str) -> list:
    bb = _import_backendbench()
    PerformanceTestResult = bb["PerformanceTestResult"]
    extract_operator_name = bb["extract_operator_name"]
    serialize_args = bb["serialize_args"]
    return [
        PerformanceTestResult(
            op_name=extract_operator_name(str(op_test.op)),
            args=serialize_args(test.args, test.kwargs),
            speedup=0.0,
            benchmark_time_ms=0.0,
            reference_time_ms=0.0,
            error_msg=reason,
            successfully_ran=False,
            test_type="performance",
        )
        for test in op_test.performance_tests
    ]


def _eval_code_impl(
    suite_name: str,
    ops: list[str] | None,
    code: str,
    op_name: str,
    file_name: str,
    expected_fn_name: str,
    module_name: str,
    raw_op_name: str,
) -> dict:
    bb = _import_backendbench()
    torch = bb["torch"]
    eval_one_op = bb["eval_one_op"]
    compile_kernel_from_string = bb["compile_kernel_from_string"]
    FeedbackInfo = bb["FeedbackInfo"]
    TorchBenchOpTest = bb["TorchBenchOpTest"]

    suite = _get_suite(suite_name, ops, device="cuda")
    op_test = suite.optests[raw_op_name]
    if suite_name == "torchbench":
        op_test = TorchBenchOpTest(raw_op_name, op_test, suite.topn)

    submission = (code or "").strip()
    correctness_score = 0.0
    performance_score = 0.0
    is_correct = False

    feedback_info = FeedbackInfo()
    feedback_info.kernel_code = submission

    if not submission:
        reason = "No code block found"
        feedback_info.compilation_error = reason
        correctness_results = _default_correctness_results(op_test, reason)
        performance_results = _default_performance_results(op_test, reason)
    else:
        try:
            kernel_fn = compile_kernel_from_string(
                submission, op_name, file_name, expected_fn_name, module_name
            )
            try:
                (
                    correctness_score,
                    performance_score,
                    correctness_results,
                    performance_results,
                ) = eval_one_op(
                    op_test.op,
                    kernel_fn,
                    op_test.correctness_tests,
                    op_test.performance_tests,
                )
            except RuntimeError as e:
                if "illegal memory access" in str(e).lower():
                    raise MemoryCorruptedError(str(e)) from e
                raise

            if any(
                "illegal memory access" in (r.error_msg or "").lower()
                for r in correctness_results
            ) or any(
                "illegal memory access" in (r.error_msg or "").lower()
                for r in performance_results
            ):
                raise MemoryCorruptedError("illegal memory access")

            is_correct = all(r.is_correct for r in correctness_results) and all(
                r.successfully_ran for r in performance_results
            )
        except (torch.cuda.CudaError, MemoryCorruptedError) as e:
            reason = str(e) or "illegal memory access"
            print(f"Illegal memory access detected, stopping fetching inputs: {reason}")
            modal.experimental.stop_fetching_inputs()
            feedback_info.compilation_error = reason
            return {
                "code": submission,
                "feedback": _format_feedback_for_env(feedback_info),
                "correctness_results": [_placeholder_correctness_result(op_name, reason)],
                "performance_results": [_placeholder_performance_result(reason)],
                "correctness_score": 0.0,
                "performance_score": 0.0,
                "is_correct": False,
            }
        except Exception as e:
            feedback_info.compilation_error = str(e)
            correctness_results = _default_correctness_results(op_test, str(e))
            performance_results = _default_performance_results(op_test, str(e))

    feedback_info.correctness_results = correctness_results
    feedback_info.performance_results = performance_results

    return {
        "code": submission,
        "feedback": _format_feedback_for_env(feedback_info),
        "correctness_results": [
            _serialize_correctness_result(r) for r in correctness_results
        ],
        "performance_results": [
            _serialize_performance_result(r) for r in performance_results
        ],
        "correctness_score": float(correctness_score),
        "performance_score": float(performance_score),
        "is_correct": is_correct,
    }


def build_dataset_gpu(suite_name: str, ops: list[str] | None) -> list[dict]:
    return _build_dataset_impl(suite_name, ops, device="cuda")


def eval_code_gpu(
    suite_name: str,
    ops: list[str] | None,
    code: str,
    op_name: str,
    file_name: str,
    expected_fn_name: str,
    module_name: str,
    raw_op_name: str,
) -> dict:
    return _eval_code_impl(
        suite_name=suite_name,
        ops=ops,
        code=code,
        op_name=op_name,
        file_name=file_name,
        expected_fn_name=expected_fn_name,
        module_name=module_name,
        raw_op_name=raw_op_name,
    )


for gpu in {"T4", "L4", "A100-80GB", "H100!", "H200", "B200"}:
    gpu_slug = gpu.lower().split("-")[0].strip("!").replace(":", "x")
    app.function(
        gpu=gpu,
        image=cuda_image,
        name=f"build_dataset_{gpu_slug}",
        timeout=180,
    )(build_dataset_gpu)
    app.function(
        gpu=gpu,
        image=cuda_image,
        name=f"eval_code_{gpu_slug}",
        timeout=180,
        max_containers=40,
    )(modal.concurrent(max_inputs=1, target_inputs=1)(eval_code_gpu))
