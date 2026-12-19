"""Orchestrator and workers: a model plans, Send runs the jobs."""
import operator
import textwrap
from typing import Annotated, Literal

from langchain.messages import AIMessage
from typing_extensions import TypedDict

import larch
from langgraph.graph import START, StateGraph
from langgraph.types import Command, Send
from larch.models import get_model
from larch.shop.tools import make_tools

TOOLS = make_tools(names=["get_order", "track_shipment"])
BY_NAME = {tool.name: tool for tool in TOOLS}
base = get_model()                       # LARCH_MODEL: a real one
model = base.bind_tools(TOOLS)


class Request(TypedDict, total=False):
    question: str
    jobs: list[str]
    parts: Annotated[list[str], operator.add]
    reply: str

class Job(TypedDict):
    call: dict                           # one planned tool call

def plan(state: Request) -> Command[Literal["worker"]]:
    calls = model.invoke(state["question"]).tool_calls
    jobs = [f"{c['name']}({c['args']['order_id']})"
            for c in calls]
    sends = [Send("worker", {"call": c}) for c in calls]
    return Command(update={"jobs": jobs}, goto=sends)

def worker(job: Job) -> dict:
    call = job["call"]
    result = BY_NAME[call["name"]].invoke(call)   # a ToolMessage
    ask = f"Where is order {call['args']['order_id']}?"
    talk = [("user", ask), AIMessage("", tool_calls=[call]),
            result]                      # its own conversation
    return {"parts": [model.invoke(talk).text]}

def join(state: Request) -> dict:
    return {"reply": " ".join(state["parts"])}

builder = StateGraph(Request)
builder.add_node(plan).add_node(worker).add_node(join)
builder.add_edge(START, "plan").add_edge("worker", "join")
graph = builder.compile()

if __name__ == "__main__":
    larch.reset()
    out = graph.invoke({"question": "Has LL-11873 shipped yet? "
                                    "And where is LL-10423?"})
    print("jobs:", ", ".join(out["jobs"]))
    print("model calls:", base.calls)
    print(textwrap.fill(out["reply"], 66))
