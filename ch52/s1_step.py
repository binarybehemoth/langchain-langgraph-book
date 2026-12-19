"""One decision at a time: the gold beginning, then one call."""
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

from dataclasses import replace

from langchain.messages import AIMessage, HumanMessage
from larch import shop
from larch.models import get_model
from larch.shop.tools import make_tools

from ch21.support_agent import build_agent
from ch51.harness import run_experiment
from ch52.shop_agent import TASKS


def steps() -> list[dict]:
    """Every expected call, after the real results of those
    before it; one-turn tasks only."""
    out = []
    for t in (t for t in TASKS.values() if len(t.messages) == 1):
        tools = {x.name: x for x in make_tools(shop.open())}
        sent = [HumanMessage(t.messages[0])]
        for i, c in enumerate(t.calls):
            out.append({"id": f"{t.id}.{i}",
                        "inputs": {"messages": list(sent)},
                        "outputs": {"task": t.id, "step": i},
                        "metadata": {"tool": c.name}})
            call = {"name": c.name, "args": c.args, "id": f"g{i}",
                    "type": "tool_call"}
            sent += [AIMessage("", tool_calls=[call]),
                     tools[c.name].invoke(call)]  # really run
    return out


def right_call(outputs, reference_outputs) -> bool:
    task = TASKS[reference_outputs["task"]]
    want = task.calls[reference_outputs["step"]]
    return replace(task, calls=(want,)).calls_ok(outputs["calls"])


def next_call(skill):
    def target(inputs: dict, seed: int) -> dict:
        agent = build_agent(get_model(skill, seed=seed))
        state = agent.invoke(inputs, interrupt_before=["tools"])
        last = state["messages"][-1]          # the decision
        return {"calls": [(c["name"], c["args"])
                          for c in last.tool_calls]}
    return target


data = steps()
for skill in ("sim-weak", "sim", "sim-strong"):
    e = run_experiment(next_call(skill), data, [right_call])
    print(f"{skill:10} {e.estimate('right_call')}, "
          f"{e.estimate('tokens').mean:,.0f} tokens per decision")
    if skill == "sim":
        for tool in "get_order", "create_ticket", "refund_order":
            print(f"{'':10} {tool:13} "
                  f"{e.estimate('right_call', tool=tool)}")
