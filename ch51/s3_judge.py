import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"  # a real model's stay
OFF = KEYS + "^OTEL_|^LANG(SMITH|CHAIN)_(?!ENDPOINT$)"
for name in list(os.environ):  # 1. no key, no tracing setting
    if re.search(OFF, name):
        del os.environ[name]
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"
LOCAL = "http://127.0.0.1:"
for name in ("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"):
    if not os.environ.get(name, "").startswith(LOCAL):
        os.environ[name] = LOCAL + "9"         # 2. discard port

from langsmith import tracing_context
from openevals.llm import create_llm_as_judge
from pydantic import BaseModel, Field

from larch.shop import gold
from larch.sim import judge_model

PROMPT = """Grade the answer against the reference.
Question: {inputs}
Answer: {outputs}
Reference: {reference_outputs}"""


class Grade(BaseModel):
    score: float = Field(description="0 (wrong) to 1 (right)")
    passed: bool
    reasoning: str


judge = judge_model().with_structured_output(Grade)   # stand-in
q = gold.questions[0]                   # q01: the tent, 30 days
for answer in ("30 days from delivery, if it is unused.",
               "You have 14 days to return it.",
               "14 days from delivery, as long as the tent is"
               " unused and in its original packaging."):
    g = judge.invoke(PROMPT.format(inputs=q.question,
                     outputs=answer, reference_outputs=q.answer))
    print(f"{g.score:.2f} {g.passed!s:5} {answer[:40]}")

judged = create_llm_as_judge(prompt=PROMPT, judge=judge_model(),
                             continuous=True)
with tracing_context(enabled=False):    # nothing leaves (51.4)
    print(judged(inputs=q.question, outputs=answer,
                 reference_outputs=q.answer)["score"])
