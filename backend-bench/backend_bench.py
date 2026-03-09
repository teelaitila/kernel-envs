import re
import verifiers as vf
from datasets import Dataset


from src.utils import load_remote_dataset
from src.config import BackendBenchConfig
from src.code_evaluator import CodeEvaluator, CodeEvaluationResult
from src.rubric import BackendBenchRubric
from src.types import TSuite, TFeedbackLoop


SYSTEM_PROMPT = """
You are an expert GPU kernel developer. Convert PyTorch code to optimized Triton kernels.

Think step-by-step and explain your reasoning.
Then, output your answer inside of <answer>...</answer> tags. The answer must be valid Python code

The code will be executed with NO pre-imported modules. You must import everything.
"""


class BackendBenchParser(vf.Parser):
    def __init__(self):
        super().__init__()
        self._pattern = re.compile(
            r"^.*?<answer>\s*\n?(.*?)\n?\s*</answer>.*?$", re.DOTALL
        )

    def parse_answer(self, completion: vf.Messages) -> str | None:
        response = completion[-1]["content"]

        match = self._pattern.match(response)

        if not match:
            return ""

        answer = match.group(1)

        code_match = re.search(r"```(?:python)?\s*\n?(.*?)```", answer, re.DOTALL)
        if code_match:
            answer = code_match.group(1).strip()

        return answer


class BackendBenchEnvironment(vf.MultiTurnEnv):
    def __init__(
        self,
        cfg: BackendBenchConfig,
        parser: vf.Parser,
        dataset: Dataset,
    ):
        """Initialize the BackendBenchEnvironment.

        Args:
            cfg (BackendBenchConfig): The configuration for the environment.
            rubric (vf.Rubric): The rubric for evaluation.
            parser (vf.Parser): The parser for user messages.
            dataset (Dataset): The dataset for evaluation.
        """
        rubric = BackendBenchRubric()
        super().__init__(
            # TODO: custom system prompt
            system_prompt=SYSTEM_PROMPT,
            eval_dataset=dataset,
            parser=parser,
            rubric=rubric,
        )
        self.cfg = cfg
        self.code_evaluator = CodeEvaluator(cfg)
        self.num_turns = cfg.num_turns

    async def setup_state(self, state, **kwargs):
        """Set up the initial state of the environment. Shouldn't be called by the user."""
        state["custom_turns"] = 0
        state["results"] = []
        state["best_result"] = None
        state["completion"] = "N/A"
        state["info"]["answer"] = "N/A"
        state["info"]["model_responses"] = []
        state["info"]["env_responses"] = []
        state["info"]["scores"] = []
        return state

    def _give_feedback(self, state: dict) -> str:
        """Construct feedback based on the current state of the environment. Shouldn't be called by the user.

        Args:
            state (dict): The current state of the environment.

        Returns:
            str: The feedback message.
        """
        if not state["results"]:
            return "No results to provide feedback on."

        result: CodeEvaluationResult = state["results"][-1]

        return result.feedback

    def _update_state_with_result(
        self, state: vf.State, result: CodeEvaluationResult
    ) -> vf.State:
        """Update the state with the result of the code evaluation. Shouldn't be called by the user.

        Args:
            state (vf.State): The current state of the environment.
            result (CodeEvaluationResult): The result of the code evaluation.

        Returns:
            vf.State: The updated state.
        """

        state["results"].append(result)
        state["custom_turns"] += 1
        state["op_name"] = state["info"]["op_name"]

        if (
            not state["best_result"] or result.score > state["best_result"].score
        ) and result.code:
            state["best_result"] = result
            state["info"]["answer"] = result.code
            state["completion"] = result.code

        state["info"]["scores"].append(result.score)
        state["info"]["env_responses"].append(result.feedback)

        return state

    async def env_response(
        self, messages: vf.Messages, state: vf.State, **kwargs
    ) -> vf.Messages:
        code = self.parser.parse_answer(messages)
        op_name = state["info"]["op_name"]
        print(
            f"Evaluating code for op {op_name}, turn {state['custom_turns'] + 1}/{self.num_turns}"
        )
        result = await self.code_evaluator(
            code=code, op_name=op_name, raw_op_name=state["info"]["raw_op_name"]
        )

        state["info"]["model_responses"].append(messages[-1]["content"])

        state = self._update_state_with_result(state, result)

        print(
            f"{state['info']['raw_op_name']} - score: {result.score} (correctness: {result.correctness_score}, performance: {result.performance_score})"
        )

        return [{"role": "user", "content": self._give_feedback(state)}]

    @vf.stop
    async def stop_condition(self, state: vf.State) -> bool:
        if not state["results"]:
            return False

        result = state["results"][-1]

        # we check for num_turns ourselves, as verifiers doesn't call env_response if turn + 1 >= max_turns
        is_completed = (
            result and result.is_correct and self.cfg.feedback_loop == "until_correct"
        ) or (state["custom_turns"] >= self.num_turns)

        return is_completed


def load_environment(
    suite: TSuite = "torchbench",
    ops: list[str] | None = None,
    gpu: str = "H100",
    num_turns: int = 1,
    feedback_loop: TFeedbackLoop = "until_max_turns",
) -> vf.Environment:
    """Load the BackendBench environment.

    Args:
        suite (Literal["smoke", "opinfo", "torchbench", "facto"], optional): The suite of tasks to evaluate. Defaults to "torchbench".
        ops (list[str] | None, optional): List of specific ops to evaluate. Defaults to None.
        gpu (str, optional): Which Modal GPU to use for evaluation. Options are `T4`, `L4`, `A100`, `H100`, `H200`, `B200`.
        num_turns (int, optional): Number of turns in the feedback loop. Defaults to 1.
        feedback_loop (Literal["until_correct", "until_max_turns", "none"], optional): How to handle the feedback loop. Defaults to "until_max_turns".

    Returns:
        vf.Environment: The BackendBench environment.
    """
    cfg = BackendBenchConfig(
        suite=suite, ops=ops, gpu=gpu, num_turns=num_turns, feedback_loop=feedback_loop
    )
    dataset = load_remote_dataset(cfg.suite, cfg.ops, cfg.gpu)
    env = BackendBenchEnvironment(
        cfg=cfg,
        dataset=dataset,
        parser=BackendBenchParser(),
    )

    return env
