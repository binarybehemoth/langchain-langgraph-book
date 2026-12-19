"""A planning step before the loop, on scenario S2."""
import textwrap

import larch
from langgraph.graph import START, StateGraph
from larch.models import call, scripted
from larch.shop.tools import SUPPORT_NAMES, make_tools
from pydantic import BaseModel
from typing_extensions import NotRequired

from ch34.agent_graph import (SYSTEM_PROMPT, AgentGraphState,
                              add_loop)

class Plan(BaseModel):
    """The steps that answer the customer, in order."""
    steps: list[str]

class Planned(AgentGraphState):
    plan: NotRequired[list[str]]

def with_plan(state) -> str:               # read at every call
    return f"{SYSTEM_PROMPT}\n\nPlan: {'; '.join(state['plan'])}."

def planned(model, tools):
    planner = model.with_structured_output(Plan)
    def plan(state) -> dict:                # one more model call
        return {"plan": planner.invoke(state["messages"]).steps}
    builder = add_loop(StateGraph(Planned), model, tools,
                       with_plan)
    builder.add_node(plan).add_edge(START, "plan")
    return builder.add_edge("plan", "model").compile()

if __name__ == "__main__":
    larch.reset()
    model = scripted(
        {"steps": ["look up LL-10423",
                   "refund the stove if USD 100.00 or less",
                   "say when the money arrives"]},
        call("get_order", order_id="LL-10423"),
        call("refund_order", order_id="LL-10423", amount=54.0,
             reason="Igniter does not spark"),
        "USD 54.00 is on its way back to your card.")
    graph = planned(model, make_tools(names=SUPPORT_NAMES))
    out = graph.invoke({"messages": [("user", "The stove in "
        "LL-10423 won't light. Refund it, please. "
        "maya.ortiz@fernmail.example")]})
    print("model calls:", model.calls,
          "| messages:", len(out["messages"]))
    last = model.last_turn.messages[0].text.split("\n")[-1]
    print("the last prompt ends:")
    print(textwrap.fill(last, 64, initial_indent="  ",
                        subsequent_indent="  "))
