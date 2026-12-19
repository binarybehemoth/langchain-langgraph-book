"""Companion to 64.6: the traps of the soft stop, then a hard
stop in the call that crosses the line and a resume."""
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

from langgraph.checkpoint.memory import InMemorySaver

import larch
from larch.cost import Budget, BudgetExceeded
from larch.models import get_model

from ch64.scout.agent import build
from ch64.scout.briefs import WEEK
from ch64.scout.budget import Frugal

ASK = {"messages": [("user", WEEK.title)]}


def soft(reserve: float, concurrency: int | None) -> str:
    larch.reset()
    budget = Budget(max_usd=0.012)
    scout = build(WEEK.lead(), model=get_model(),  # lead SCRIPTED
                  middleware=[Frugal(budget, reserve)])
    config = {"callbacks": [budget], "recursion_limit": 40}
    if concurrency:
        config["max_concurrency"] = concurrency
    try:
        scout.invoke(ASK, config)
        return f"finished at USD {budget.usd:.4f}"
    except BudgetExceeded as e:
        return f"{type(e).__name__} at USD {budget.usd:.4f}"


for reserve, concurrency in ((0.005, None), (0.004, 1)):
    how = "one at a time" if concurrency else "in parallel"
    print(f"soft, reserve {reserve}, {how}:",
          soft(reserve, concurrency))

larch.reset()
lead = WEEK.lead("The report is ready.")   # SCRIPTED, a step more
scout = build(lead, model=get_model(),
              checkpointer=InMemorySaver())
thread = {"configurable": {"thread_id": "week-51"}}
budget = Budget(max_usd=0.012)            # no Frugal: hard only
try:
    scout.invoke(ASK, {**thread, "callbacks": [budget],
                       "recursion_limit": 40})
except BudgetExceeded as e:
    print(f"hard: {type(e).__name__} after {budget.calls} calls",
          f"at USD {budget.usd:.4f}")
state = scout.get_state(thread)
print("next:", state.next, "| files kept:",
      len(state.values["files"]))
fresh = Budget(max_usd=0.012)
out = scout.invoke(None, {**thread, "callbacks": [fresh],
                          "recursion_limit": 40})
print(f"resumed: {fresh.calls} call, USD {fresh.usd:.4f},",
      out["messages"][-1].text)
