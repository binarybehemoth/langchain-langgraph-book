"""A bounded check after the draft: every amount from a tool."""
import re
from typing import Literal

import larch
from langchain.messages import RemoveMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from larch.models import call, scripted
from larch.shop.tools import SUPPORT_NAMES, make_tools
from typing_extensions import NotRequired

from ch34.agent_graph import (SYSTEM_PROMPT, AgentGraphState,
                              add_loop)

AMOUNT = re.compile(r"\d+\.\d+")

class Checked(AgentGraphState):
    critique: NotRequired[str]
    rounds: NotRequired[int]

def with_critique(state) -> str:           # read at every call
    note = state.get("critique")
    return SYSTEM_PROMPT + (f"\n\nFix: {note}" if note else "")

def check(state) -> Command[Literal["model", "__end__"]]:
    draft, rounds = state["messages"][-1], state.get("rounds", 0)
    facts = SYSTEM_PROMPT + " ".join(
        m.text for m in state["messages"] if m.type == "tool")
    known = {float(x) for x in AMOUNT.findall(facts)}
    wrong = [x for x in AMOUNT.findall(draft.text)
             if float(x) not in known]
    if not wrong or rounds == 2:           # passed, or give up
        return Command(goto=END)
    return Command(goto="model", update={
        "messages": [RemoveMessage(id=draft.id)],  # not kept
        "critique": f"USD {wrong[0]} is in no tool result.",
        "rounds": rounds + 1})

if __name__ == "__main__":
    larch.reset()
    model = scripted(call("get_order", order_id="LL-10423"),
                     "The Spark 2 stove cost USD 45.00.",
                     "The Spark 2 stove cost USD 54.00.")
    builder = add_loop(StateGraph(Checked), model,
                       make_tools(names=SUPPORT_NAMES),
                       with_critique, done="check")
    graph = (builder.add_node(check).add_edge(START, "model")
             .compile())
    out = graph.invoke({"messages": [
        ("user", "What did the stove in LL-10423 cost?")]})
    print("answer:", out["messages"][-1].text)
    print("kept:", [m.type for m in out["messages"]],
          "| model calls:", model.calls)
    print("critique:", out["critique"], "| rounds:", out["rounds"])
