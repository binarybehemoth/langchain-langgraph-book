"""The 80 policy questions as a dataset, two evaluators, a target.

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

from ch16.retrievers import best
from ch18.rag import two_step
from larch.models import get_model
from larch.shop import gold


def dataset(**where) -> list[dict]:
    """80 examples with LangSmith's keys; dataset(type="fact")."""
    return [{"id": q.id,
             "inputs": {"question": q.question},
             "outputs": {"answer": q.answer,
                         "facts": list(q.facts),
                         "doc_ids": list(q.doc_ids)},
             "metadata": {"type": q.type}}
            for q in gold.questions
            if all(getattr(q, k) == v for k, v in where.items())]


def states(answer: str, fact: str) -> bool:   # "5" not in "15"
    pattern = r"(?<![\d.])" + re.escape(fact.lower()) + r"(?!\d)"
    return re.search(pattern, answer.lower()) is not None


def correct(outputs: dict, reference_outputs: dict) -> bool:
    facts = reference_outputs["facts"]  # every one stated?
    if not facts:                       # no answer exists:
        return outputs["abstained"]     # "I do not know" is right
    return all(states(outputs["answer"], f) for f in facts)


def right_source(outputs: dict, reference_outputs: dict):
    want = set(reference_outputs["doc_ids"])    # share cited
    if not want:                        # nothing to cite
        return {"key": "right_source", "score": None}
    return len(want & set(outputs["sources"])) / len(want)


def target(k: int = 4, model: str | None = None):
    """The two-step chain of 18.1 as a target; the harness
    passes the number of the repetition as the seed."""
    def answer(inputs: dict, seed: int = 0) -> dict:
        llm = get_model(model, seed=seed)
        chain = two_step(llm, best(k), k=k)
        out = chain.invoke(inputs["question"])
        return {key: out[key]
                for key in ("answer", "sources", "abstained")}
    return answer
