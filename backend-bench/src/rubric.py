import verifiers as vf


class BackendBenchRubric(vf.Rubric):
    def __init__(self):
        super().__init__()

        self.add_reward_func(
            last_reward,
            0.0,
        )
        self.add_reward_func(
            best_reward,
            1.0,
        )
        self.add_reward_func(
            test_accuracy,
            0.0,
        )
        self.add_reward_func(
            perf_accuracy,
            0.0,
        )
        self.add_reward_func(
            best_run_performance_score,
            0.0,
        )
        self.add_reward_func(
            best_run_correctness_score,
            0.0,
        )


def last_reward(
    prompt: vf.Messages,
    completion: vf.Messages,
    answer: str,
    state: vf.State,
    task: str,
    info: vf.Info,
    **kwargs,
) -> float:
    return state["results"][-1].score


def best_reward(
    prompt: vf.Messages,
    completion: vf.Messages,
    answer: str,
    state: vf.State,
    task: str,
    info: vf.Info,
    **kwargs,
) -> float:
    if not state["best_result"]:
        return 0.0
    return state["best_result"].score


def test_accuracy(
    prompt: vf.Messages,
    completion: vf.Messages,
    answer: str,
    state: vf.State,
    task: str,
    info: vf.Info,
    **kwargs,
) -> float:
    if not state["best_result"]:
        return 0.0
    return sum(
        1 for cr in state["best_result"].correctness_results if cr.is_correct
    ) / len(state["best_result"].correctness_results)


def perf_accuracy(
    prompt: vf.Messages,
    completion: vf.Messages,
    answer: str,
    state: vf.State,
    task: str,
    info: vf.Info,
    **kwargs,
) -> float:
    if not state["best_result"]:
        return 0.0
    return sum(
        1 for pr in state["best_result"].performance_results if pr.successfully_ran
    ) / len(state["best_result"].performance_results)


def best_run_performance_score(
    prompt: vf.Messages,
    completion: vf.Messages,
    answer: str,
    state: vf.State,
    task: str,
    info: vf.Info,
    **kwargs,
) -> float:
    if not state["best_result"]:
        return 0.0
    return state["best_result"].performance_score


def best_run_correctness_score(
    prompt: vf.Messages,
    completion: vf.Messages,
    answer: str,
    state: vf.State,
    task: str,
    info: vf.Info,
    **kwargs,
) -> float:
    if not state["best_result"]:
        return 0.0
    return state["best_result"].correctness_score
