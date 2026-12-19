"""The analyst: an agent whose numbers must have a pedigree."""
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

from pathlib import Path

from langchain.agents import create_agent
from langchain.agents.middleware import (AgentMiddleware,
                                         hook_config)
from langchain.messages import AIMessage, HumanMessage

from ch65.analyst import checks
from ch65.analyst.data import schema
from ch65.analyst.tools import Work, make_tools

PROMPT = """You are the shop's analyst. Query with run_sql and say
what each query asks. For a breakdown, query the total first, as
one number, and pass its name as parts_of. Compute with python,
never in your head. In the answer, say what the numbers contain.
Schema:
"""
SORRY = "I could not answer this from the data: "


class Traced(AgentMiddleware):
    """No answer leaves with a number that no result holds."""
    state_schema = Work

    def __init__(self, rounds: int = 2):
        self.rounds = rounds

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        last = state["messages"][-1]
        found = checks.traced(last.text, state)
        if last.tool_calls or not found:
            return None
        why = "; ".join(found)
        sent = sum(m.name == "checker" for m in state["messages"])
        if sent >= self.rounds:
            return {"messages": [AIMessage(SORRY + why,
                                           id=last.id)]}
        return {"jump_to": "model", "messages": [
            HumanMessage("Not ready: " + why, name="checker")]}


def build(model, con, *, folder=None, rounds=2, **kwargs):
    return create_agent(model, make_tools(con, folder),
                        system_prompt=PROMPT + schema(con),
                        middleware=[Traced(rounds)], **kwargs)


def shown(out: dict) -> str:
    """The answer with its queries: what a reader can check."""
    lines = [out["messages"][-1].text]
    for name, table in out["tables"].items():
        lines += [f"-- {name}, {len(table['rows'])} row(s):"
                  f" {table['asks']}", table["sql"]]
    return "\n".join(lines + [f"-- chart: {Path(c).name}"
                              for c in out["charts"]])
