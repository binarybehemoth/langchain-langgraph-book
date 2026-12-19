"""The scorecard's middle rows in detail: every seed, every kind
of wrong answer, tokens and calls, and the paired comparison of
the harness of 51.8 (companion file of 65.6)."""
import os
import re

KEYS = "" if os.environ.get("LARCH_MODEL") else \
    r"KEY|(?<!TIK)TOKEN|SECRET|PASSWORD|"
for name in list(os.environ):       # no key, no tracing variable
    if re.search(KEYS + r"^OTEL_|^LANGSMITH_|^LANGCHAIN_", name):
        del os.environ[name]
os.environ["LANGSMITH_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGCHAIN_ENDPOINT"] = "http://127.0.0.1:9"
os.environ["LANGSMITH_CONFIG_FILE"] = "no-login-profile.json"

from collections import Counter

from langchain_core.callbacks import UsageMetadataCallbackHandler

import larch
from larch.cost import cost
from larch import shop
from larch.models import get_model
from larch.shop import gold

from ch51.harness import run_experiment
from ch65.analyst import checks
from ch65.analyst.agent import SORRY, build
from ch65.analyst.data import open_data
from ch65.analyst.evaluate import outcome, scorecard, unchecked

GOLD = {q.id: q for q in gold.sql_questions}
DATA = [{"id": q.id, "inputs": {"id": q.id, "question": q.question},
         "outputs": {}, "metadata": {}} for q in gold.sql_questions]
KEYS3 = ("right", "declined", "wrong")
PRICED = ("gpt-6-luna", "claude-opus-5-5")   # read 2026-12-15


def kind(q, out, mark):
    """Why an answer is wrong or declined."""
    table = out["tables"].get("result")
    if mark == "declined":
        why = out["messages"][-1].text[len(SORRY):].split(";")[0]
        return f"declined: {re.sub(r'[0-9.,]+', 'N', why)} {q.id}"
    if mark != "wrong":
        return mark
    if table is None:
        return "wrong: no query"
    if checks.traced(out["messages"][-1].text, out):
        return f"wrong: a number of no result {q.id}"
    rows = sorted(map(repr, (tuple(r.values())
                             for r in table["rows"])))
    if rows == sorted(map(repr, q.rows)):
        return f"wrong: order only {q.id}"
    return f"wrong: other rows {q.id}"


USED = {}                    # design -> its usage callback


def target(make):
    USED[make.__name__] = used = UsageMetadataCallbackHandler()

    def answer(inputs, seed):
        model = get_model(seed=seed)
        q = GOLD[inputs["id"]]
        out = make(model, CON).invoke(
            {"messages": [("human", q.question)]},
            {"callbacks": [used]})
        mark = outcome(q, out)
        return {"mark": mark, "kind": kind(q, out, mark),
                "calls": model.calls}
    return answer


def grades(outputs):
    return [{"key": k, "score": float(outputs["mark"] == k)}
            for k in KEYS3] + [{"key": "calls",
                                "score": outputs["calls"]}]


larch.reset()
CON = open_data(shop.open())
runs = {make.__name__: run_experiment(
            target(make), DATA, [grades], repetitions=5,
            name=make.__name__) for make in (unchecked, build)}
for name, run in runs.items():
    print(f"== {name}")
    for seed in range(5):
        marks = Counter(r.outputs["mark"] for r in run.rows
                        if r.repetition == seed)
        print(f"  seed {seed}:", *(marks[k] for k in KEYS3))
    kinds = Counter(r.outputs["kind"] for r in run.rows)
    for k, n in sorted(kinds.items()):
        if not k.startswith("right"):
            print(f"  {n:3} {k}")
    print("  tokens a question:", run.estimate("tokens"))
    print("  model calls:", run.estimate("calls"))
    (usage,) = USED[name].usage_metadata.values()
    per = {k: usage[k] / len(run.rows)
           for k in ("input_tokens", "output_tokens")}
    print(f"  {per['input_tokens']:,.0f} in, "
          f"{per['output_tokens']:,.0f} out a question")
    print("  per 1,000:", ", ".join(
        f"{m} USD {1000 * cost(per, m):.2f}" for m in PRICED))
for key in KEYS3:
    c = runs["build"].compare(runs["unchecked"], key)
    print(f"analyst - unchecked, {key}: {c.diff}")
    print(f"  up {c.better}, down {c.worse}, p = {c.p:.3f}")
for make in (unchecked, build):    # seeds no rule was written for
    card = scorecard(lambda m: make(m, CON), seeds=range(10, 15))
    print(f"seeds 10-14, {make.__name__}:",
          *(card[k] for k in KEYS3))
