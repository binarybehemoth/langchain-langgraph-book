"""The harness against larch.bench on the gold tasks of 21.7
(seeds 0 and 1, 120 runs): same verdicts, seconds and tokens?
Not printed in the chapter; 51.8 quotes its result. About 30 s."""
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

from langchain.messages import HumanMessage

from larch import bench, shop
from larch.models import get_model
from larch.shop import gold

from ch21.support_agent import build_agent
from ch51.harness import run_experiment

TASKS = {t.id: t for t in gold.agent_tasks}
data = [{"id": t.id, "inputs": {"messages": list(t.messages)},
         "outputs": {"task": t.id}, "metadata": {"kind": t.kind}}
        for t in gold.agent_tasks]


def build(s, seed):
    return build_agent(get_model(seed=seed), shop=s)


def agent(inputs: dict, seed: int) -> dict:
    """One task as bench runs it: a fresh shop, every turn."""
    s = shop.open()
    shop.use(s)
    a, history = build(s, seed), []
    for turn in inputs["messages"]:
        sent = history + [HumanMessage(turn)]
        state = a.invoke({"messages": sent}, {"recursion_limit": 51})
        history = list(state["messages"])
    calls = [(c["name"], c["args"]) for m in history
             if m.type == "ai" for c in m.tool_calls]
    return {"calls": calls, "shop": s}


def solved(outputs: dict, reference_outputs: dict) -> bool:
    task = TASKS[reference_outputs["task"]]
    return (task.calls_ok(outputs["calls"])
            and not task.failures(outputs["shop"]))


mine = run_experiment(agent, data, [solved], repetitions=2,
                      name="support agent")
theirs = bench.run_tasks(build, seeds=(0, 1))
pairs = list(zip(mine.rows, theirs.rows))
print(mine.table())
print("larch.bench:", theirs.rate)
print("same verdict:", sum(a.scores["solved"] == b.passed
                           for a, b in pairs), "of", len(pairs))
print("same seconds:", sum(round(a.seconds, 6) == b.seconds
                           for a, b in pairs))     # microseconds
print("same tokens: ", sum(a.tokens == b.tokens_in + b.tokens_out
                           for a, b in pairs))
