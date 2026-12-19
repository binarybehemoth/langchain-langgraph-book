"""The judge of Chapter 51: a chat model grades one answer.

Like every file of Chapter 51, the module first removes API keys
from its own process and points LangSmith's endpoints at this
machine, so that nothing it runs can reach a hosted service.
"""
import os
import re

_KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"  # a real model's stay
_OFF = _KEYS + "^OTEL_|^LANG(SMITH|CHAIN)_(?!ENDPOINT$)"
for _name in list(os.environ):  # 1. no key, no tracing setting
    if re.search(_OFF, _name):
        del os.environ[_name]
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"
_LOCAL = "http://127.0.0.1:"
for _name in ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"):
    if not os.environ.get(_name, "").startswith(_LOCAL):
        os.environ[_name] = _LOCAL + "9"      # 2. discard port

from pydantic import BaseModel, Field

from larch.sim import judge_model

PROMPT = """Grade the answer against the reference.
Question: {inputs}
Answer: {outputs}
Reference: {reference_outputs}"""


class Grade(BaseModel):
    """The verdict the judge must return."""
    score: float = Field(description="0 (wrong) to 1 (right)")
    passed: bool
    reasoning: str


def grade(question: str, answer: str, reference: str, *,
          strictness: float = 0.5, model=None) -> Grade:
    """One verdict; without a model, the simulated judge."""
    judge = model or judge_model(strictness=strictness)
    return judge.with_structured_output(Grade).invoke(
        PROMPT.format(inputs=question, outputs=answer,
                      reference_outputs=reference))
