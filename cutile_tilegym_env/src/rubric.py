from __future__ import annotations

import verifiers as vf


class TileGymPyGpuBenchRubric(vf.Rubric):
    def __init__(self, parser: vf.Parser | None = None):
        super().__init__(parser=parser)

        self.add_reward_func(self.reward, 1.0)
        self.add_metric(self.correctness_score, 0.0)
        self.add_metric(self.performance_score, 0.0)
        self.add_metric(self.is_passed, 0.0)

    async def reward(self, state: vf.State, **kwargs) -> float:
        best = state.get("best_result")
        return float(best.score) if best is not None else 0.0

    async def correctness_score(self, state: vf.State, **kwargs) -> float:
        best = state.get("best_result")
        return float(best.correctness_score) if best is not None else 0.0

    async def performance_score(self, state: vf.State, **kwargs) -> float:
        best = state.get("best_result")
        return float(best.performance_score) if best is not None else 0.0

    async def is_passed(self, state: vf.State, **kwargs) -> float:
        best = state.get("best_result")
        if best is None:
            return 0.0
        return 1.0 if best.status == "PASSED" else 0.0
