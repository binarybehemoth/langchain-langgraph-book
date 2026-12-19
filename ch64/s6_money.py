"""Companion to 64.6: where the money of one job goes, and what
the default file tools would add to every call of the lead."""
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

from deepagents import create_deep_agent
from langchain.agents.middleware import TodoListMiddleware

import larch
from larch import tokens
from larch.cost import Budget, cost
from larch.models import get_model

from ch54.guard import CostGuard
from ch64.scout.agent import LEAD, Checked, build, write_report
from ch64.scout.briefs import WEEK
from ch64.scout.researcher import researcher


def job(make, *more):
    """Run WEEK; return the budget, the lead and the result."""
    larch.reset()
    lead = WEEK.lead()                       # SCRIPTED lead
    budget = Budget()
    out = make(lead, *more).invoke(
        {"messages": [("user", WEEK.title)]},
        {"callbacks": [budget], "recursion_limit": 40})
    return budget, lead, out


def ours(lead, *middleware):
    return build(lead, model=get_model(), middleware=middleware)


def default_files(lead):                 # all seven file tools
    return create_deep_agent(
        lead, tools=[write_report],
        subagents=[researcher(get_model())],
        middleware=[TodoListMiddleware(), Checked()],
        system_prompt=LEAD)


budget, lead, out = job(ours)
mine = [m.usage_metadata for m in out["messages"]
        if m.type == "ai"]                  # the lead's own calls
used = {k: sum(u[k] for u in mine)
        for k in ("input_tokens", "output_tokens")}
print(f"job: {budget.calls} calls, {budget.input_tokens:,} in,",
      f"{budget.output_tokens} out, USD {budget.usd:.4f}")
print("lead:", [u["input_tokens"] for u in mine],
      f"= {used['input_tokens']:,}",
      f"({used['input_tokens'] / budget.input_tokens:.0%}),",
      f"USD {cost(used, 'larch-sim-1'):.4f}")
last = {k: sum(u[k] for u in mine[-2:])
        for k in ("input_tokens", "output_tokens")}
print(f"the lead's last two calls: USD",
      f"{cost(last, 'larch-sim-1'):.4f}")
print("researchers:",
      f"{budget.input_tokens - used['input_tokens']:,} in")
fat, lead2, out2 = job(default_files)
calls = [m.usage_metadata["input_tokens"]
         for m in out2["messages"] if m.type == "ai"]
print(f"default file tools: USD {fat.usd:.4f},",
      f"{fat.input_tokens:,} in; the lead's calls {calls}")
for tool in lead2.last_turn.tools:
    name = tool["function"]["name"]
    print(f"  {name:12} {tokens.count_tools([tool]):5,} tokens")
for limit in (0.012, 0.005):             # 54.8's guard
    spent, _, out = job(ours, CostGuard(limit))
    print(f"CostGuard({limit}): USD {spent.usd:.4f} spent,",
          "last:", out["messages"][-1].text[:28])
