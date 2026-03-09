from concurrent.futures import ThreadPoolExecutor

import modal
from datasets import Dataset


APP_NAME = "backend-bench-env-runner"


def modal_gpu_slug(gpu: str) -> str:
    return gpu.lower().split("-")[0].strip("!").replace(":", "x")


def modal_function(prefix: str, gpu: str) -> modal.Function:
    return modal.Function.from_name(APP_NAME, f"{prefix}_{modal_gpu_slug(gpu)}")


def load_remote_dataset(suite: str, ops: list[str] | None, gpu: str) -> Dataset:
    fn = modal_function("build_dataset", gpu)
    with ThreadPoolExecutor(max_workers=1) as executor:
        rows = executor.submit(fn.remote, suite_name=suite, ops=ops).result()
    return Dataset.from_list(rows)
