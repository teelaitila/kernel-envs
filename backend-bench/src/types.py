from typing import Literal


TSuite = Literal["smoke", "opinfo", "torchbench", "facto"]

TFeedbackLoop = Literal["until_correct", "until_max_turns", "none"]
